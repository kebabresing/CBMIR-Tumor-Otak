"""
Error Analysis CBMIR Tumor Otak (konfigurasi terbaik: ResNet50, Skenario Original).

Pipeline identik dengan notebook.py (dedup pHash, 5-fold GroupKFold per pasien,
validation split per pasien dari train-fold, fine-tuning layer4, embedding GAP + L2,
cosine retrieval, Rocchio RF dengan grid search di validation), ditambah analisis:
  1. Matriks kebingungan top-10 retrieval (kelas apa yang muncul untuk tiap kelas kueri)
  2. Confusion matrix klasifikasi (head softmax) sebagai pembanding
  3. Distribusi AP per kelas (sebelum & sesudah RF) dan proporsi kueri gagal
  4. Pengaruh ukuran tumor (dari tumorMask) terhadap AP
  5. Contoh kueri berhasil vs gagal beserta top-5 hasil
  6. t-SNE embedding kueri uji (fold 1)
  7. Kurva training/validation (fold 1)

Output: ./error_analysis/
Jalankan: python error_analysis.py
"""
import json
import math
import random
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import cv2
import h5py
import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torch.optim as optim
import torchvision.models as models
from PIL import Image as PILImage
from sklearn.manifold import TSNE
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- config
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "brain_tumor_data"
OUT_DIR = ROOT / "results" / "error_analysis"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
CLASS_LIST = ["Meningioma", "Glioma", "Pituitary"]
IMG_SIZE = 224
BATCH_SIZE = 128
NUM_EPOCHS = 50
LR = 1e-4
PATIENCE = 7
NUM_CLASSES = 3
DROPOUT = 0.5
VAL_FRAC = 0.15
TOP_K = 10

print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'})", flush=True)

# ---------------------------------------------------------------- download
FIGSHARE_URL = "https://ndownloader.figshare.com/articles/1512427/versions/5"
main_zip = DATA_DIR / "brainTumorDataPublic.zip"
mat_files = sorted(DATA_DIR.rglob("*.mat"))
if len(mat_files) < 3000:
    if not main_zip.exists():
        print(f"Downloading dataset from {FIGSHARE_URL} ...", flush=True)
        part = main_zip.with_suffix(".zip.part")
        urllib.request.urlretrieve(FIGSHARE_URL, str(part))
        part.rename(main_zip)
    print("Extracting ...", flush=True)
    with zipfile.ZipFile(main_zip) as zf:
        zf.extractall(DATA_DIR)
    for sz in sorted(DATA_DIR.rglob("*.zip")):
        if sz == main_zip:
            continue
        try:
            with zipfile.ZipFile(sz) as zf:
                zf.extractall(DATA_DIR)
        except zipfile.BadZipFile:
            pass
    mat_files = sorted(DATA_DIR.rglob("*.mat"))
print(f"Total .mat files: {len(mat_files)}", flush=True)

# ---------------------------------------------------------------- load
records, raw_images, masks = [], [], []
for fp in mat_files:
    try:
        with h5py.File(fp, "r") as f:
            if "cjdata" not in f:
                continue
            cj = f["cjdata"]
            records.append({
                "path": str(fp),
                "label": int(cj["label"][0, 0]),
                "pid": "".join(chr(int(c)) for c in cj["PID"][:].flatten()).strip(),
            })
            raw_images.append(np.array(cj["image"][:]).T)
            masks.append(np.array(cj["tumorMask"][:]).T.astype(bool))
    except Exception as e:
        print(f"Skipping {fp.name}: {e}", flush=True)
df = pd.DataFrame(records)
print(f"Loaded {len(df)} slices, {df['pid'].nunique()} patients", flush=True)

# ---------------------------------------------------------------- dedup (sama dengan notebook)
hashes = []
for im in raw_images:
    f = im.astype(np.float64)
    u8 = ((f - f.min()) / (f.max() - f.min() + 1e-8) * 255).astype(np.uint8)
    hashes.append(str(imagehash.phash(PILImage.fromarray(u8), hash_size=16)))
df["phash"] = hashes
df["src_idx"] = np.arange(len(df))
seen, remove = {}, []
for i, row in df.iterrows():
    h = row["phash"]
    if h in seen:
        if row["pid"] != seen[h]:
            remove.append(i)
    else:
        seen[h] = row["pid"]
n_same_hash_total = int(df["phash"].duplicated(keep=False).sum())
print(f"Slices sharing a pHash (any patient): {n_same_hash_total}", flush=True)
print(f"Cross-patient near-duplicates removed: {len(remove)}", flush=True)
clean = df.drop(remove).reset_index(drop=True)

# ukuran & lokasi tumor dari mask
areas, cy, cx = [], [], []
for s in clean["src_idx"].values:
    m = masks[s]
    areas.append(m.sum() / m.size)
    ys, xs = np.nonzero(m)
    cy.append(ys.mean() / m.shape[0] if len(ys) else np.nan)
    cx.append(xs.mean() / m.shape[1] if len(xs) else np.nan)
clean["tumor_area_pct"] = np.array(areas) * 100
clean["tumor_cy"] = cy
clean["tumor_cx"] = cx

# ---------------------------------------------------------------- folds
labels_np = clean["label"].values
pids = clean["pid"].values
fold_splits = list(GroupKFold(n_splits=5).split(np.arange(len(clean)), labels_np, pids))

# ---------------------------------------------------------------- tensors
def minmax_u8(image):
    f = image.astype(np.float64)
    return ((f - f.min()) / (f.max() - f.min() + 1e-8) * 255).astype(np.uint8)

def resize(u8):
    interp = cv2.INTER_AREA if max(u8.shape) > IMG_SIZE else cv2.INTER_LINEAR
    return cv2.resize(u8, (IMG_SIZE, IMG_SIZE), interpolation=interp)

orig_np = np.stack([resize(minmax_u8(raw_images[s])) for s in clean["src_idx"].values])
X = torch.from_numpy(orig_np).to(DEVICE)
Y = torch.from_numpy((labels_np - 1).astype(np.int64)).to(DEVICE)

MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def prepare_batch(xb):
    x = xb.float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
    x = (x - MEAN) / STD
    return x.contiguous(memory_format=torch.channels_last)

def iterate(idx, bs, shuffle):
    idx_t = torch.as_tensor(idx, device=DEVICE, dtype=torch.long)
    if shuffle:
        idx_t = idx_t[torch.randperm(len(idx_t), device=DEVICE)]
    for s in range(0, len(idx_t), bs):
        b = idx_t[s:s + bs]
        if shuffle and len(b) < 2:
            continue
        yield prepare_batch(X[b]), Y[b]

# ---------------------------------------------------------------- model
class ResNet50Model(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        self.backbone = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool,
                                      base.layer1, base.layer2, base.layer3)
        self.layer4 = base.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2048, NUM_CLASSES))
        for p in self.backbone.parameters():
            p.requires_grad = False

    def forward(self, x):
        x = self.pool(self.layer4(self.backbone(x))).flatten(1)
        return self.classifier(x), x

def set_train_mode(model):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()

def train_model(model, train_idx, val_idx):
    model = model.to(DEVICE).to(memory_format=torch.channels_last)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    best, best_state, bad = float("inf"), None, 0
    hist = []
    for ep in range(NUM_EPOCHS):
        set_train_mode(model)
        tl, tc, tn = 0.0, 0, 0
        for xb, yb in iterate(train_idx, BATCH_SIZE, True):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_AMP):
                out, _ = model(xb)
            loss = crit(out.float(), yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb)
            tc += (out.argmax(1) == yb).sum().item()
            tn += len(yb)
        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in iterate(val_idx, BATCH_SIZE * 2, False):
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_AMP):
                    out, _ = model(xb)
                vl += crit(out.float(), yb).item() * len(yb)
                vc += (out.argmax(1) == yb).sum().item()
                vn += len(yb)
        tl, ta, vl, va = tl / tn, tc / tn, vl / vn, vc / vn
        hist.append({"epoch": ep + 1, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
        sched.step(vl)
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, hist

@torch.no_grad()
def embed(model, idx):
    model.eval()
    embs, logits = [], []
    for xb, _ in iterate(idx, BATCH_SIZE * 2, False):
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_AMP):
            out, e = model(xb)
        embs.append(Fn.normalize(e.float(), dim=1))
        logits.append(out.float())
    return torch.cat(embs), torch.cat(logits)

# ---------------------------------------------------------------- retrieval utils
def ap_from_sims(sims, ql, gl):
    ranked = torch.argsort(sims, dim=1, descending=True)
    rel = (gl[ranked] == ql[:, None]).float()
    cum = rel.cumsum(1)
    ranks = torch.arange(1, rel.size(1) + 1, device=rel.device, dtype=rel.dtype)
    ap = ((cum / ranks) * rel).sum(1) / rel.sum(1).clamp(min=1)
    return ap, rel, ranked

def rocchio(q, g, gl, ql, a, b, c, k=TOP_K):
    top = (q @ g.T).topk(k, dim=1).indices
    te = g[top]
    rel = (gl[top] == ql[:, None]).float().unsqueeze(-1)
    nrel = 1 - rel
    rm = (te * rel).sum(1) / rel.sum(1).clamp(min=1)
    nm = (te * nrel).sum(1) / nrel.sum(1).clamp(min=1)
    qn = a * q + b * rm - c * nm
    return qn / qn.norm(dim=1, keepdim=True).clamp(min=1e-12)

def rf_query(q, ql, g, gl, a, b, c, n):
    for _ in range(n):
        q = rocchio(q, g, gl, ql, a, b, c)
    return q

def grid_rf(q, ql, g, gl):
    best_m, best_p = 0.0, (1.0, 0.75, 0.15, 1)
    for b in [0.5, 0.75, 1.0]:
        for c in [0.0, 0.15, 0.25]:
            for n in [1, 2]:
                ap, _, _ = ap_from_sims(rf_query(q.clone(), ql, g, gl, 1.0, b, c, n) @ g.T, ql, gl)
                if ap.mean().item() > best_m:
                    best_m, best_p = ap.mean().item(), (1.0, b, c, n)
    return best_p

# ---------------------------------------------------------------- main loop
per_query, fold_summary, histories = [], [], {}
topk_conf = np.zeros((3, 3))
cls_conf = np.zeros((3, 3), dtype=int)
tsne_payload = None
t_start = time.time()

for fi, (tr_idx, te_idx) in enumerate(fold_splits):
    t0 = time.time()
    torch.manual_seed(SEED + fi)
    np.random.seed(SEED + fi)
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED + fi)
    sub_pos, val_pos = next(gss.split(np.arange(len(tr_idx)), groups=pids[tr_idx]))
    sub_idx, val_idx = tr_idx[sub_pos], tr_idx[val_pos]

    model, hist = train_model(ResNet50Model(), sub_idx, val_idx)
    histories[fi + 1] = hist

    g_emb, _ = embed(model, tr_idx)
    q_emb, q_logits = embed(model, te_idx)
    g_lab = Y[torch.as_tensor(tr_idx, device=DEVICE)]
    q_lab = Y[torch.as_tensor(te_idx, device=DEVICE)]

    ap, rel, ranked = ap_from_sims(q_emb @ g_emb.T, q_lab, g_lab)
    p10 = rel[:, :TOP_K].mean(1)

    sp = torch.as_tensor(sub_pos, device=DEVICE)
    vp = torch.as_tensor(val_pos, device=DEVICE)
    rfp = grid_rf(g_emb[vp], g_lab[vp], g_emb[sp], g_lab[sp])
    q_rf = rf_query(q_emb.clone(), q_lab, g_emb, g_lab, *rfp)
    ap_rf, rel_rf, _ = ap_from_sims(q_rf @ g_emb.T, q_lab, g_lab)

    top_idx_local = ranked[:, :TOP_K].cpu().numpy()
    top_lab = g_lab[ranked[:, :TOP_K]].cpu().numpy()
    q_lab_np = q_lab.cpu().numpy()
    pred = q_logits.argmax(1).cpu().numpy()
    for i in range(len(te_idx)):
        for l in top_lab[i]:
            topk_conf[q_lab_np[i], l] += 1
        cls_conf[q_lab_np[i], pred[i]] += 1
        per_query.append({
            "fold": fi + 1,
            "idx": int(te_idx[i]),
            "pid": pids[te_idx[i]],
            "label": CLASS_LIST[q_lab_np[i]],
            "ap": ap[i].item(),
            "ap_rf": ap_rf[i].item(),
            "p10": p10[i].item(),
            "p10_rf": rel_rf[i, :TOP_K].mean().item(),
            "cls_pred": CLASS_LIST[pred[i]],
            "top10_idx": " ".join(str(int(tr_idx[j])) for j in top_idx_local[i]),
            "top10_lab": " ".join(CLASS_LIST[l] for l in top_lab[i]),
            "tumor_area_pct": clean.loc[te_idx[i], "tumor_area_pct"],
            "tumor_cy": clean.loc[te_idx[i], "tumor_cy"],
            "tumor_cx": clean.loc[te_idx[i], "tumor_cx"],
        })
    fs = {"fold": fi + 1, "n_query": len(te_idx), "n_gallery": len(tr_idx), "epochs": len(hist),
          "mAP": ap.mean().item(), "P@10": p10.mean().item(), "mAP_RF": ap_rf.mean().item(),
          "cls_acc": float((pred == q_lab_np).mean()), "rf_params": rfp}
    fold_summary.append(fs)
    print(f"Fold {fi+1}: epochs={len(hist)} mAP={fs['mAP']:.4f} P@10={fs['P@10']:.4f} "
          f"mAP+RF={fs['mAP_RF']:.4f} acc={fs['cls_acc']:.4f} rf={rfp} ({time.time()-t0:.0f}s)", flush=True)

    if fi == 0:
        tsne_payload = (q_emb.cpu().numpy(), q_lab_np, p10.cpu().numpy())
    del model
    torch.cuda.empty_cache()

print(f"Total time: {(time.time()-t_start)/60:.1f} min", flush=True)

pq = pd.DataFrame(per_query)
pq.to_csv(OUT_DIR / "per_query_results.csv", index=False)
pd.DataFrame(fold_summary).to_csv(OUT_DIR / "fold_summary.csv", index=False)

# ---------------------------------------------------------------- summaries
topk_pct = topk_conf / topk_conf.sum(1, keepdims=True) * 100
cls_rec = cls_conf.diagonal() / cls_conf.sum(1)
cls_prec = cls_conf.diagonal() / cls_conf.sum(0)

size_bins = pd.qcut(clean["tumor_area_pct"], 3, labels=["Kecil", "Sedang", "Besar"])
bin_edges = pd.qcut(clean["tumor_area_pct"], 3, retbins=True)[1]
pq["size_bin"] = pd.cut(pq["tumor_area_pct"], bins=bin_edges, labels=["Kecil", "Sedang", "Besar"], include_lowest=True)

per_class = {}
for c in CLASS_LIST:
    s = pq[pq["label"] == c]
    pat = s.groupby("pid")["ap"].mean()
    per_class[c] = {
        "n_query": int(len(s)),
        "n_patients": int(s["pid"].nunique()),
        "mean_ap": s["ap"].mean(), "mean_ap_rf": s["ap_rf"].mean(),
        "mean_p10": s["p10"].mean(), "mean_p10_rf": s["p10_rf"].mean(),
        "median_ap": s["ap"].median(),
        "pct_query_p10_lt_50": float((s["p10"] < 0.5).mean() * 100),
        "pct_query_p10_eq_100": float((s["p10"] == 1.0).mean() * 100),
        "pct_patients_meanap_lt_70": float((pat < 0.7).mean() * 100),
        "median_tumor_area_pct": s["tumor_area_pct"].median(),
        "median_area_failed": s.loc[s["p10"] < 0.5, "tumor_area_pct"].median(),
        "median_area_success": s.loc[s["p10"] >= 0.9, "tumor_area_pct"].median(),
        "ap_by_size": s.groupby("size_bin")["ap"].mean().to_dict(),
        "n_by_size": s.groupby("size_bin")["ap"].size().to_dict(),
        "cls_recall": float(cls_rec[CLASS_LIST.index(c)]),
        "cls_precision": float(cls_prec[CLASS_LIST.index(c)]),
    }

summary = {
    "dedup": {"n_loaded": len(df), "n_shared_hash": n_same_hash_total, "n_removed": len(remove), "n_clean": len(clean)},
    "folds": fold_summary,
    "overall": {"mAP": pq["ap"].mean(), "mAP_RF": pq["ap_rf"].mean(), "P@10": pq["p10"].mean(),
                "mAP_fold_mean": float(np.mean([f["mAP"] for f in fold_summary])),
                "mAP_fold_std": float(np.std([f["mAP"] for f in fold_summary])),
                "mAP_RF_fold_mean": float(np.mean([f["mAP_RF"] for f in fold_summary])),
                "mAP_RF_fold_std": float(np.std([f["mAP_RF"] for f in fold_summary])),
                "P10_fold_mean": float(np.mean([f["P@10"] for f in fold_summary])),
                "P10_fold_std": float(np.std([f["P@10"] for f in fold_summary])),
                "cls_acc": float(cls_conf.trace() / cls_conf.sum())},
    "topk_confusion_pct": {CLASS_LIST[i]: dict(zip(CLASS_LIST, topk_pct[i].round(2))) for i in range(3)},
    "cls_confusion": {CLASS_LIST[i]: dict(zip(CLASS_LIST, cls_conf[i].tolist())) for i in range(3)},
    "size_bin_edges_pct": bin_edges.tolist(),
    "per_class": per_class,
}
with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "serif", "font.size": 10})

# 1. confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
sns.heatmap(topk_pct, annot=True, fmt=".1f", cmap="Blues", xticklabels=CLASS_LIST, yticklabels=CLASS_LIST,
            ax=axes[0], cbar_kws={"label": "%"}, vmin=0, vmax=100)
axes[0].set_xlabel("Kelas citra pada top-10 hasil")
axes[0].set_ylabel("Kelas citra kueri")
axes[0].set_title("(a) Komposisi top-10 retrieval (%)")
sns.heatmap(cls_conf, annot=True, fmt="d", cmap="Oranges", xticklabels=CLASS_LIST, yticklabels=CLASS_LIST,
            ax=axes[1], cbar_kws={"label": "jumlah irisan"})
axes[1].set_xlabel("Prediksi kelas (head klasifikasi)")
axes[1].set_ylabel("Kelas sebenarnya")
axes[1].set_title("(b) Confusion matrix klasifikasi")
plt.tight_layout()
fig.savefig(OUT_DIR / "fig_confusion.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# 2. AP distribution before/after RF
long = pd.concat([
    pq[["label", "ap"]].rename(columns={"ap": "AP"}).assign(Kondisi="Tanpa RF"),
    pq[["label", "ap_rf"]].rename(columns={"ap_rf": "AP"}).assign(Kondisi="Dengan Rocchio RF"),
])
long["AP"] *= 100
fig, ax = plt.subplots(figsize=(8, 4.2))
sns.boxplot(data=long, x="label", y="AP", hue="Kondisi", order=CLASS_LIST, ax=ax,
            palette=["#4C72B0", "#DD8452"], fliersize=2)
ax.set_xlabel("Kelas kueri")
ax.set_ylabel("Average Precision per kueri (%)")
ax.set_title("Distribusi AP per kueri (5 lipatan uji)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(OUT_DIR / "fig_ap_distribution.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# 3. AP vs tumor size
tab = pq.groupby(["label", "size_bin"])["ap"].mean().unstack() * 100
tab = tab.loc[CLASS_LIST]
fig, ax = plt.subplots(figsize=(8, 4.2))
tab.plot(kind="bar", ax=ax, color=["#C44E52", "#8172B2", "#55A868"], rot=0)
ax.set_xlabel("Kelas kueri")
ax.set_ylabel("Rata-rata AP (%)")
e = bin_edges
ax.legend([f"Kecil (<{e[1]:.2f}%)", f"Sedang ({e[1]:.2f}-{e[2]:.2f}%)", f"Besar (>{e[2]:.2f}%)"],
          title="Luas tumor / luas citra", fontsize=8)
ax.set_title("Rata-rata AP berdasarkan ukuran tumor")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.3)
for cont in ax.containers:
    ax.bar_label(cont, fmt="%.1f", fontsize=7)
plt.tight_layout()
fig.savefig(OUT_DIR / "fig_ap_vs_tumor_size.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# 4. retrieval examples (berhasil vs gagal per kelas)
rng = np.random.default_rng(SEED)
rows = []
for c in CLASS_LIST:
    s = pq[pq["label"] == c]
    good = s[(s["p10"] == 1.0) & (s["ap"] >= s["ap"].quantile(0.75))]
    good_row = good.iloc[rng.integers(len(good))] if len(good) else s.sort_values("ap").iloc[-1]
    bad_row = s.sort_values(["p10", "ap"]).iloc[0]
    rows += [(c, "Berhasil", good_row), (c, "Gagal", bad_row)]

NSHOW = 5
fig, axes = plt.subplots(len(rows), NSHOW + 1, figsize=(2.0 * (NSHOW + 1), 2.15 * len(rows)))
short = {"Meningioma": "Men", "Glioma": "Gli", "Pituitary": "Pit"}
for r, (c, kind, row) in enumerate(rows):
    qi = int(row["idx"])
    ax = axes[r, 0]
    ax.imshow(orig_np[qi], cmap="gray")
    ax.set_title(f"KUERI {short[c]} ({kind})\nAP={row['ap']*100:.1f}%  P@10={row['p10']*100:.0f}%", fontsize=8)
    for sp_ in ax.spines.values():
        sp_.set_edgecolor("#1f4e9c"); sp_.set_linewidth(3)
    ax.set_xticks([]); ax.set_yticks([])
    top_idx = [int(t) for t in row["top10_idx"].split()]
    for j in range(NSHOW):
        gi = top_idx[j]
        gl = CLASS_LIST[labels_np[gi] - 1]
        ok = gl == c
        ax = axes[r, j + 1]
        ax.imshow(orig_np[gi], cmap="gray")
        ax.set_title(f"#{j+1} {short[gl]}", fontsize=8, color="green" if ok else "red")
        for sp_ in ax.spines.values():
            sp_.set_edgecolor("green" if ok else "red"); sp_.set_linewidth(3)
        ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
fig.savefig(OUT_DIR / "fig_retrieval_examples.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# 5. t-SNE fold 1
qe, ql, qp10 = tsne_payload
z = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(qe)
fig, ax = plt.subplots(figsize=(6.5, 5.2))
colors = ["#C44E52", "#4C72B0", "#55A868"]
for k, c in enumerate(CLASS_LIST):
    m = ql == k
    ax.scatter(z[m, 0], z[m, 1], s=10, alpha=0.6, c=colors[k], label=c)
fail = qp10 < 0.5
ax.scatter(z[fail, 0], z[fail, 1], s=40, facecolors="none", edgecolors="black", linewidths=0.9,
           label="Kueri gagal (P@10 < 50%)")
ax.set_title("t-SNE embedding kueri uji (lipatan 1)")
ax.set_xticks([]); ax.set_yticks([])
ax.legend(fontsize=8, loc="best")
plt.tight_layout()
fig.savefig(OUT_DIR / "fig_tsne.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# 6. training curves fold 1
h = pd.DataFrame(histories[1])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(h["epoch"], h["train_loss"], "o-", ms=3, label="Training")
axes[0].plot(h["epoch"], h["val_loss"], "s-", ms=3, label="Validation")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-entropy loss"); axes[0].set_title("(a) Loss")
axes[1].plot(h["epoch"], h["train_acc"] * 100, "o-", ms=3, label="Training")
axes[1].plot(h["epoch"], h["val_acc"] * 100, "s-", ms=3, label="Validation")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Akurasi (%)"); axes[1].set_title("(b) Akurasi")
best_ep = int(h["val_loss"].idxmin()) + 1
for a in axes:
    a.axvline(best_ep, color="gray", ls="--", lw=1)
    a.grid(alpha=0.3); a.legend()
plt.tight_layout()
fig.savefig(OUT_DIR / "fig_training_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)
pd.concat({k: pd.DataFrame(v) for k, v in histories.items()}, names=["fold"]).to_csv(OUT_DIR / "training_history.csv")

print(json.dumps(summary["overall"], indent=2, default=float), flush=True)
print("DONE", flush=True)
