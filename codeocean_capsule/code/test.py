"""
Code Ocean Offline Reproducible Testing Script — CBMIR Tumor Otak (CE-MRI).

100% offline:
- Tidak mengunduh dataset atau bobot pretrained dari internet.
- Membaca class_labels.json dan dataset (.mat / .zip) dari /data secara read-only.
- Memuat model terlatih (.pth fp16/fp32) dari /data/saved_models/ dengan weights=None.
- Menghasilkan seluruh output evaluasi ke /results/:
  - evaluation_metrics.txt, classification_report.csv, confusion_matrix.png
  - table3_results.csv, table4_per_class.csv, table5_sota.csv, full_results.csv
  - sample_images.png, mAP_comparison.png, mAP_vs_RF.png, metrics_heatmap.png
  - error_analysis/ (summary.json, CSV, dan 6 grafik analisis)
"""
import argparse
import gc
import json
import random
import shutil
import tempfile
import time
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
import torchvision.models as models
from PIL import Image as PILImage
from sklearn.manifold import TSNE
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Konfigurasi tetap (identik dengan notebook training & train.py)
# ---------------------------------------------------------------------------
SEED = 42
DEFAULT_CLASS_NAMES = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
IMG_SIZE = 224
NUM_CLASSES = 3
DROPOUT = 0.5
VAL_FRAC = 0.15
TOP_K = 10

SCENARIOS = {
    "Original": "original",
    "Augmentation": "original",
    "Preprocess+Aug": "preprocessed",
}
SCENARIO_SLUG = {
    "Original": "Skenario1_Original",
    "Augmentation": "Skenario2_Augmentation",
    "Preprocess+Aug": "Skenario3_PreprocessAug",
}
EMBED_DIMS = {"EfficientNet-B0": 1280, "ResNet50": 2048, "DenseNet121": 1024}


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_class_labels(data_dir: Path):
    for cand in [data_dir / "class_labels.json", Path(__file__).resolve().parent.parent / "data" / "class_labels.json"]:
        if cand.exists():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            cnames = {int(k): str(v) for k, v in raw.items()}
            clist = [cnames[k] for k in sorted(cnames)]
            print(f"Loaded class_labels.json from {cand}: {cnames}", flush=True)
            return cnames, clist
    return DEFAULT_CLASS_NAMES, [DEFAULT_CLASS_NAMES[k] for k in sorted(DEFAULT_CLASS_NAMES)]


# ---------------------------------------------------------------------------
# Definisi Arsitektur (100% offline: weights=None)
# ---------------------------------------------------------------------------
class EfficientNetB0(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed_dim = 1280
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(1280, NUM_CLASSES))

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(x), x


class ResNet50Model(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=None)
        self.embed_dim = 2048
        self.backbone = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3,
        )
        self.layer4 = base.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2048, NUM_CLASSES))

    def forward(self, x):
        x = self.pool(self.layer4(self.backbone(x))).flatten(1)
        return self.classifier(x), x


class DenseNet121Model(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.densenet121(weights=None)
        self.embed_dim = 1024
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(1024, NUM_CLASSES))

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.features(x), inplace=False)).flatten(1)
        return self.classifier(x), x


MODEL_REGISTRY = {
    "EfficientNet-B0": EfficientNetB0,
    "ResNet50": ResNet50Model,
    "DenseNet121": DenseNet121Model,
}


# ---------------------------------------------------------------------------
# Utilitas Dataset (read-only safe untuk /data Code Ocean)
# ---------------------------------------------------------------------------
def resolve_mat_files(data_dir: Path):
    mat_files = sorted(data_dir.rglob("*.mat"))
    if len(mat_files) >= 3000:
        return mat_files

    zip_files = sorted(data_dir.rglob("*.zip"))
    if not zip_files:
        return mat_files

    tmp_extract = Path(tempfile.gettempdir()) / "cbmir_extracted_data"
    tmp_extract.mkdir(parents=True, exist_ok=True)
    cached_mats = sorted(tmp_extract.rglob("*.mat"))
    if len(cached_mats) >= 3000:
        return cached_mats

    print(f"Mengekstrak arsip dataset dari {data_dir} ke {tmp_extract} (offline)...", flush=True)
    for zpath in zip_files:
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(tmp_extract)
        except zipfile.BadZipFile:
            pass

    for sub_zip in sorted(tmp_extract.rglob("*.zip")):
        try:
            with zipfile.ZipFile(sub_zip, "r") as zf2:
                zf2.extractall(tmp_extract)
        except zipfile.BadZipFile:
            pass

    return sorted(tmp_extract.rglob("*.mat"))


def preprocess_s3(image):
    """Scenario 3: percentile clip, min-max, crop (Otsu), CLAHE."""
    img = image.copy().astype(np.float64)
    p1, p99 = np.percentile(img, [1, 99])
    img = np.clip(img, p1, p99)
    img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is not None and len(coords) > 100:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 5
        img = img[
            max(0, y - pad):min(img.shape[0], y + h + pad),
            max(0, x - pad):min(img.shape[1], x + w + pad),
        ]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def minmax_u8(image):
    f = image.astype(np.float64)
    return ((f - f.min()) / (f.max() - f.min() + 1e-8) * 255).astype(np.uint8)


def resize_u8(u8):
    interp = cv2.INTER_AREA if max(u8.shape) > IMG_SIZE else cv2.INTER_LINEAR
    return cv2.resize(u8, (IMG_SIZE, IMG_SIZE), interpolation=interp)


def load_fold_splits(data_dir: Path, pids: np.ndarray, labels_np: np.ndarray):
    """Load fixed patient-level 5-fold splits (independent of scikit-learn version)."""
    for cand in [data_dir / "fold_splits.json", Path(__file__).resolve().parent.parent / "data" / "fold_splits.json"]:
        if cand.exists():
            spec = json.loads(cand.read_text(encoding="utf-8"))
            fold_splits, val_pids_per_fold = [], []
            for fobj in sorted(spec["folds"], key=lambda x: x["fold"]):
                test_set = set(fobj["test_pids"])
                te_idx = np.where(np.isin(pids, list(test_set)))[0]
                tr_idx = np.where(~np.isin(pids, list(test_set)))[0]
                assert len(set(pids[tr_idx]) & set(pids[te_idx])) == 0, "Patient leak!"
                fold_splits.append((tr_idx, te_idx))
                val_pids_per_fold.append(fobj.get("val_pids"))
            print(f"Loaded fixed patient-level splits from {cand} ({len(fold_splits)} folds, {len(np.unique(pids))} patients)", flush=True)
            return fold_splits, val_pids_per_fold

    print("fold_splits.json tidak ditemukan — memakai fallback GroupKFold(n_splits=5).", flush=True)
    gkf = GroupKFold(n_splits=5)
    fold_splits = list(gkf.split(np.arange(len(pids)), labels_np, pids))
    for tr_idx, te_idx in fold_splits:
        assert len(set(pids[tr_idx]) & set(pids[te_idx])) == 0, "Patient leak!"
    return fold_splits, [None] * len(fold_splits)


def load_and_prepare_dataset(data_dir: Path, results_dir: Path, device: torch.device, class_names: dict):
    mat_files = resolve_mat_files(data_dir)
    if len(mat_files) < 100:
        raise FileNotFoundError(
            f"Dataset .mat tidak ditemukan di {data_dir} (ditemukan {len(mat_files)} file). "
            "Upload brainTumorDataPublic.zip atau folder .mat ke /data/testing_dataset/ Code Ocean."
        )
    print(f"Total .mat files ditemukan: {len(mat_files)}", flush=True)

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
        except Exception as exc:
            print(f"Skipping {fp.name}: {exc}", flush=True)

    dataset_df = pd.DataFrame(records)
    print(f"Loaded {len(dataset_df)} slices, {dataset_df['pid'].nunique()} patients", flush=True)

    fig_samples, axes = plt.subplots(1, 3, figsize=(12, 4))
    for k, lbl in enumerate(sorted(class_names)):
        pos = dataset_df.index[dataset_df["label"] == lbl][0]
        axes[k].imshow(raw_images[pos], cmap="gray")
        axes[k].set_title(class_names[lbl])
        axes[k].axis("off")
    plt.suptitle("Contoh Gambar per Kelas")
    plt.tight_layout()
    fig_samples.savefig(results_dir / "sample_images.png", dpi=150, bbox_inches="tight")
    plt.close(fig_samples)

    hashes = [str(imagehash.phash(PILImage.fromarray(minmax_u8(im)), hash_size=16)) for im in raw_images]
    df_hashed = dataset_df.copy()
    df_hashed["phash"] = hashes
    df_hashed["src_idx"] = np.arange(len(df_hashed))

    seen, remove_idx = {}, []
    for i, row in df_hashed.iterrows():
        h = row["phash"]
        if h in seen:
            if row["pid"] != seen[h]:
                remove_idx.append(i)
        else:
            seen[h] = row["pid"]

    n_shared_hash = int(df_hashed["phash"].duplicated(keep=False).sum())
    clean_df = df_hashed.drop(remove_idx).reset_index(drop=True) if remove_idx else df_hashed.reset_index(drop=True)
    print(f"Dataset after dedup: {len(clean_df)} slices, {clean_df['pid'].nunique()} patients", flush=True)

    areas, cy_list, cx_list = [], [], []
    for s in clean_df["src_idx"].values:
        m = masks[s]
        areas.append(m.sum() / m.size * 100.0)
        ys, xs = np.nonzero(m)
        cy_list.append(ys.mean() / m.shape[0] if len(ys) else np.nan)
        cx_list.append(xs.mean() / m.shape[1] if len(xs) else np.nan)

    clean_df["tumor_area_pct"] = areas
    clean_df["tumor_cy"] = cy_list
    clean_df["tumor_cx"] = cx_list

    labels_np = clean_df["label"].values
    pids = clean_df["pid"].values
    fold_splits, val_pids_per_fold = load_fold_splits(data_dir, pids, labels_np)

    print("Menyiapkan tensor gambar (original & preprocessed)...", flush=True)
    orig_list, prep_list = [], []
    for src_i in clean_df["src_idx"].values:
        raw = raw_images[src_i]
        orig_list.append(resize_u8(minmax_u8(raw)))
        prep_list.append(resize_u8(preprocess_s3(raw)))

    orig_np = np.stack(orig_list)
    prep_np = np.stack(prep_list)
    tensors = {
        "original": torch.from_numpy(orig_np).to(device),
        "preprocessed": torch.from_numpy(prep_np).to(device),
    }
    labels_t = torch.from_numpy((labels_np - 1).astype(np.int64)).to(device)

    del raw_images, masks, orig_list, prep_list, prep_np
    gc.collect()

    dedup_info = {
        "n_loaded": len(dataset_df),
        "n_shared_hash": n_shared_hash,
        "n_removed": len(remove_idx),
        "n_clean": len(clean_df),
    }
    return clean_df, labels_np, pids, fold_splits, val_pids_per_fold, orig_np, tensors, labels_t, dedup_info


# ---------------------------------------------------------------------------
# Utilitas Inferensi & Evaluasi Retrieval
# ---------------------------------------------------------------------------
def load_model_checkpoint(model_cls, ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    model = model_cls()
    model.load_state_dict(state_fp32)
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()
    return model, ckpt if isinstance(ckpt, dict) else {}


@torch.no_grad()
def extract_embeddings(model, x_tensor, y_tensor, idx, device, eval_batch_size, use_amp, amp_dtype, return_logits=False):
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)

    embs, logits = [], []
    for s in range(0, len(idx_t), eval_batch_size):
        b = idx_t[s:s + eval_batch_size]
        xb = x_tensor[b].float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        xb = (xb - mean_t) / std_t
        if device.type == "cuda":
            xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out, emb = model(xb)
        embs.append(Fn.normalize(emb.float(), p=2, dim=1))
        if return_logits:
            logits.append(out.float())

    emb_t = torch.cat(embs)
    if return_logits:
        return emb_t, y_tensor[idx_t], torch.cat(logits)
    return emb_t, y_tensor[idx_t]


def ap_from_sims(sims, q_labels, g_labels, return_ranked=False):
    ranked = torch.argsort(sims, dim=1, descending=True)
    rel = (g_labels[ranked] == q_labels[:, None]).float()
    cum = rel.cumsum(dim=1)
    ranks = torch.arange(1, rel.size(1) + 1, device=rel.device, dtype=rel.dtype)
    ap = ((cum / ranks) * rel).sum(1) / rel.sum(1).clamp(min=1)
    if return_ranked:
        return ap, rel, ranked
    return ap, rel


def single_query_latency_ms(q, g, device, n=100):
    n = min(n, len(q))
    for i in range(min(5, n)):
        torch.argsort(g @ q[i], descending=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n):
        torch.argsort(g @ q[i], descending=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000


def evaluate_retrieval(q_embs, q_labels, g_embs, g_labels, device):
    sims = q_embs @ g_embs.T
    ap, rel = ap_from_sims(sims, q_labels, g_labels)
    total_rel = (g_labels[None, :] == q_labels[:, None]).sum(1).float().clamp(min=1)

    p5 = rel[:, :5].mean(1)
    p10 = rel[:, :10].mean(1)
    p20 = rel[:, :20].mean(1)
    r10 = rel[:, :10].sum(1) / total_rel
    f1 = 2 * p10 * r10 / (p10 + r10 + 1e-8)

    metrics = {
        "P@5": p5.mean().item(), "P@10": p10.mean().item(), "P@20": p20.mean().item(),
        "R@10": r10.mean().item(), "F1@10": f1.mean().item(), "mAP": ap.mean().item(),
        "time_ms": single_query_latency_ms(q_embs, g_embs, device),
    }

    per_class = {}
    for c in range(NUM_CLASSES):
        mask = q_labels == c
        if mask.any():
            per_class[c] = {
                "p10": p10[mask].mean().item(),
                "r10": r10[mask].mean().item(),
                "f1_10": f1[mask].mean().item(),
                "ap": ap[mask].mean().item(),
            }
        else:
            per_class[c] = {"p10": 0.0, "r10": 0.0, "f1_10": 0.0, "ap": 0.0}
    return metrics, per_class


def rocchio_batch(q, g, g_labels, q_labels, alpha, beta, gamma, top_k=TOP_K):
    sims = q @ g.T
    top = sims.topk(top_k, dim=1).indices
    top_embs = g[top]
    rel = (g_labels[top] == q_labels[:, None]).float().unsqueeze(-1)
    nrel = 1.0 - rel
    rel_mean = (top_embs * rel).sum(1) / rel.sum(1).clamp(min=1)
    nrel_mean = (top_embs * nrel).sum(1) / nrel.sum(1).clamp(min=1)
    q_new = alpha * q + beta * rel_mean - gamma * nrel_mean
    return q_new / q_new.norm(dim=1, keepdim=True).clamp(min=1e-12)


def apply_rf_queries(q_embs, q_labels, g_embs, g_labels, alpha, beta, gamma, n_iter, top_k=TOP_K):
    q = q_embs.clone()
    for _ in range(n_iter):
        q = rocchio_batch(q, g_embs, g_labels, q_labels, alpha, beta, gamma, top_k)
    return q


def eval_with_rf(q_embs, q_labels, g_embs, g_labels, alpha, beta, gamma, n_iter, top_k=TOP_K):
    q = apply_rf_queries(q_embs, q_labels, g_embs, g_labels, alpha, beta, gamma, n_iter, top_k)
    ap, _ = ap_from_sims(q @ g_embs.T, q_labels, g_labels)
    return ap.mean().item()


def grid_search_rf(q_embs, q_labels, g_embs, g_labels):
    best_map, best_p = 0.0, (1.0, 0.75, 0.15, 1)
    for a in [1.0]:
        for b in [0.5, 0.75, 1.0]:
            for g in [0.0, 0.15, 0.25]:
                for n in [1, 2]:
                    m = eval_with_rf(q_embs, q_labels, g_embs, g_labels, a, b, g, n)
                    if m > best_map:
                        best_map, best_p = m, (a, b, g, n)
    return best_map, best_p


# ---------------------------------------------------------------------------
# Pencarian Checkpoint Model & Visualisasi Hasil
# ---------------------------------------------------------------------------
def build_checkpoint_index(search_roots):
    index = {}
    for root in search_roots:
        if root is None or not root.exists():
            continue
        for p in sorted(root.rglob("*.pth")):
            index.setdefault(p.name, p)
    return index


def save_main_tables_and_figures(results_df: pd.DataFrame, best_cfg: dict, class_list: list, results_dir: Path):
    display_cols = [
        "Scenario", "Model", "Embed_Dim",
        "P@5", "P@10", "P@20", "R@10", "F1@10", "mAP", "mAP+RF", "Time_ms",
    ]
    table3 = results_df[display_cols].copy()
    table3.to_csv(results_dir / "table3_results.csv", index=False)
    results_df.to_csv(results_dir / "full_results.csv", index=False)

    pf = best_cfg["per_class_folds"]
    col_map = {"p10": "P@10 (%)", "r10": "R@10 (%)", "f1_10": "F1@10 (%)", "ap": "AP (%)"}
    t4_rows = []
    for ci, cn in enumerate(class_list):
        r = {"Kelas": cn}
        for k, col in col_map.items():
            v = [fold[ci][k] for fold in pf]
            r[col] = f"{np.mean(v)*100:.2f}±{np.std(v)*100:.2f}"
        t4_rows.append(r)
    macro = {"Kelas": "Macro Avg"}
    for col in col_map.values():
        macro[col] = f"{np.mean([float(r2[col].split('±')[0]) for r2 in t4_rows]):.2f}"
    t4_rows.append(macro)
    table4_df = pd.DataFrame(t4_rows)
    table4_df.to_csv(results_dir / "table4_per_class.csv", index=False)

    sota_rows = [
        {"Metode": "Yang et al. (2012) [16]", "mAP (%)": "87.30", "P@10 (%)": "89.30"},
        {"Metode": "Huang et al. (2012) [15]", "mAP (%)": "91.00", "P@10 (%)": "91.70"},
        {"Metode": "Huang et al. (2014) [17]", "mAP (%)": "91.80", "P@10 (%)": "93.10"},
        {"Metode": "Cheng et al. (2016) [18]", "mAP (%)": "94.80", "P@10 (%)": "—"},
        {"Metode": "Lee et al. (2026) [3]", "mAP (%)": "89.16", "P@10 (%)": "94.08"},
    ]
    br = results_df.loc[results_df["mAP_mean"].idxmax()]
    sota_rows.append({
        "Metode": f"Ours ({br['Model']}, {br['Scenario']})",
        "mAP (%)": f"{br['mAP_mean']*100:.2f}",
        "P@10 (%)": f"{br['P@10_mean']*100:.2f}",
    })
    sota_rows.append({
        "Metode": "Ours + Rocchio RF",
        "mAP (%)": f"{br['mAP+RF_mean']*100:.2f}",
        "P@10 (%)": "—",
    })
    pd.DataFrame(sota_rows).to_csv(results_dir / "table5_sota.csv", index=False)

    # Plot 1: mAP comparison
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    scenarios_u = results_df["Scenario"].unique()
    model_list_u = results_df["Model"].unique()
    x_pos = np.arange(len(scenarios_u))
    bar_w = 0.25 if len(model_list_u) > 1 else 0.4
    for k, m in enumerate(model_list_u):
        vals = []
        for s in scenarios_u:
            sub = results_df[(results_df["Scenario"] == s) & (results_df["Model"] == m)]
            vals.append(sub["mAP_mean"].values[0] * 100 if len(sub) else 0.0)
        ax1.bar(x_pos + k * bar_w, vals, bar_w, label=m)
    ax1.set_xticks(x_pos + bar_w * (len(model_list_u) - 1) / 2)
    ax1.set_xticklabels(scenarios_u)
    ax1.set_ylabel("mAP (%)")
    ax1.set_title("mAP per Skenario & Model")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig1.savefig(results_dir / "mAP_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig1)

    # Plot 2: mAP vs mAP+RF
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    bar_labels = [f"{r['Scenario']}\n{r['Model']}" for _, r in results_df.iterrows()]
    x2 = np.arange(len(bar_labels))
    ax2.bar(x2 - 0.2, results_df["mAP_mean"].values * 100, 0.4, label="mAP", color="steelblue")
    ax2.bar(x2 + 0.2, results_df["mAP+RF_mean"].values * 100, 0.4, label="mAP+RF", color="coral")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(bar_labels, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("mAP (%)")
    ax2.set_title("mAP vs mAP + Rocchio RF")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig2.savefig(results_dir / "mAP_vs_RF.png", dpi=150, bbox_inches="tight")
    plt.close(fig2)

    # Plot 3: Heatmap
    fig3, ax3 = plt.subplots(figsize=(12, max(4, 0.65 * len(results_df) + 2)))
    m_cols = ["P@5_mean", "P@10_mean", "P@20_mean", "R@10_mean", "F1@10_mean", "mAP_mean", "mAP+RF_mean"]
    hdata = results_df[m_cols].values * 100
    ylabels = [f"{r['Scenario']} / {r['Model']}" for _, r in results_df.iterrows()]
    sns.heatmap(
        hdata, annot=True, fmt=".1f", cmap="YlOrRd",
        xticklabels=["P@5", "P@10", "P@20", "R@10", "F1@10", "mAP", "mAP+RF"],
        yticklabels=ylabels, ax=ax3,
    )
    ax3.set_title("Heatmap Metrik Retrieval (%)")
    plt.tight_layout()
    fig3.savefig(results_dir / "metrics_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig3)
    return table3, table4_df


def save_error_analysis(
    per_query, fold_summary, histories, topk_conf, cls_conf, tsne_payload,
    clean_df, labels_np, orig_np, dedup_info, class_list, ea_dir: Path,
):
    ea_dir.mkdir(parents=True, exist_ok=True)
    pq = pd.DataFrame(per_query)
    bin_edges = pd.qcut(clean_df["tumor_area_pct"], 3, retbins=True)[1]
    pq["size_bin"] = pd.cut(
        pq["tumor_area_pct"], bins=bin_edges, labels=["Kecil", "Sedang", "Besar"], include_lowest=True
    )

    pq.to_csv(ea_dir / "per_query_results.csv", index=False)
    pd.DataFrame(fold_summary).to_csv(ea_dir / "fold_summary.csv", index=False)
    if histories:
        pd.concat({k: pd.DataFrame(v) for k, v in histories.items()}, names=["fold"]).to_csv(
            ea_dir / "training_history.csv"
        )

    topk_pct = topk_conf / topk_conf.sum(1, keepdims=True) * 100
    cls_rec = cls_conf.diagonal() / cls_conf.sum(1)
    cls_prec = cls_conf.diagonal() / cls_conf.sum(0)

    per_class_ea = {}
    for c in class_list:
        s = pq[pq["label"] == c]
        pat = s.groupby("pid")["ap"].mean()
        per_class_ea[c] = {
            "n_query": int(len(s)),
            "n_patients": int(s["pid"].nunique()),
            "mean_ap": s["ap"].mean(),
            "mean_ap_rf": s["ap_rf"].mean(),
            "mean_p10": s["p10"].mean(),
            "mean_p10_rf": s["p10_rf"].mean(),
            "median_ap": s["ap"].median(),
            "pct_query_p10_lt_50": float((s["p10"] < 0.5).mean() * 100),
            "pct_query_p10_eq_100": float((s["p10"] == 1.0).mean() * 100),
            "pct_patients_meanap_lt_70": float((pat < 0.7).mean() * 100),
            "median_tumor_area_pct": s["tumor_area_pct"].median(),
            "median_area_failed": s.loc[s["p10"] < 0.5, "tumor_area_pct"].median(),
            "median_area_success": s.loc[s["p10"] >= 0.9, "tumor_area_pct"].median(),
            "ap_by_size": s.groupby("size_bin")["ap"].mean().to_dict(),
            "n_by_size": s.groupby("size_bin")["ap"].size().to_dict(),
            "cls_recall": float(cls_rec[class_list.index(c)]),
            "cls_precision": float(cls_prec[class_list.index(c)]),
        }

    summary = {
        "dedup": dedup_info,
        "folds": fold_summary,
        "overall": {
            "mAP": pq["ap"].mean(),
            "mAP_RF": pq["ap_rf"].mean(),
            "P@10": pq["p10"].mean(),
            "mAP_fold_mean": float(np.mean([f["mAP"] for f in fold_summary])),
            "mAP_fold_std": float(np.std([f["mAP"] for f in fold_summary])),
            "mAP_RF_fold_mean": float(np.mean([f["mAP_RF"] for f in fold_summary])),
            "mAP_RF_fold_std": float(np.std([f["mAP_RF"] for f in fold_summary])),
            "P10_fold_mean": float(np.mean([f["P@10"] for f in fold_summary])),
            "P10_fold_std": float(np.std([f["P@10"] for f in fold_summary])),
            "cls_acc": float(cls_conf.trace() / cls_conf.sum()),
        },
        "topk_confusion_pct": {class_list[i]: dict(zip(class_list, topk_pct[i].round(2))) for i in range(NUM_CLASSES)},
        "cls_confusion": {class_list[i]: dict(zip(class_list, cls_conf[i].tolist())) for i in range(NUM_CLASSES)},
        "size_bin_edges_pct": bin_edges.tolist(),
        "per_class": per_class_ea,
    }
    with open(ea_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))

    plt.rcParams.update({"font.family": "serif", "font.size": 10})

    # 1. Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    sns.heatmap(
        topk_pct, annot=True, fmt=".1f", cmap="Blues",
        xticklabels=class_list, yticklabels=class_list,
        ax=axes[0], cbar_kws={"label": "%"}, vmin=0, vmax=100,
    )
    axes[0].set_xlabel("Kelas citra pada top-10 hasil")
    axes[0].set_ylabel("Kelas citra kueri")
    axes[0].set_title("(a) Komposisi top-10 retrieval (%)")
    sns.heatmap(
        cls_conf, annot=True, fmt="d", cmap="Oranges",
        xticklabels=class_list, yticklabels=class_list,
        ax=axes[1], cbar_kws={"label": "jumlah irisan"},
    )
    axes[1].set_xlabel("Prediksi kelas (head klasifikasi)")
    axes[1].set_ylabel("Kelas sebenarnya")
    axes[1].set_title("(b) Confusion matrix klasifikasi")
    plt.tight_layout()
    fig.savefig(ea_dir / "fig_confusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. AP distribution
    long_ap = pd.concat([
        pq[["label", "ap"]].rename(columns={"ap": "AP"}).assign(Kondisi="Tanpa RF"),
        pq[["label", "ap_rf"]].rename(columns={"ap_rf": "AP"}).assign(Kondisi="Dengan Rocchio RF"),
    ])
    long_ap["AP"] *= 100
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.boxplot(
        data=long_ap, x="label", y="AP", hue="Kondisi", order=class_list,
        ax=ax, palette=["#4C72B0", "#DD8452"], fliersize=2,
    )
    ax.set_xlabel("Kelas kueri")
    ax.set_ylabel("Average Precision per kueri (%)")
    ax.set_title("Distribusi AP per kueri (5 lipatan uji)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(ea_dir / "fig_ap_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. AP vs tumor size
    tab_size = pq.groupby(["label", "size_bin"])["ap"].mean().unstack().loc[class_list] * 100
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tab_size.plot(kind="bar", ax=ax, color=["#C44E52", "#8172B2", "#55A868"], rot=0)
    ax.set_xlabel("Kelas kueri")
    ax.set_ylabel("Rata-rata AP (%)")
    ax.legend(
        [f"Kecil (<{bin_edges[1]:.2f}%)", f"Sedang ({bin_edges[1]:.2f}-{bin_edges[2]:.2f}%)", f"Besar (>{bin_edges[2]:.2f}%)"],
        title="Luas tumor / luas citra", fontsize=8,
    )
    ax.set_title("Rata-rata AP berdasarkan ukuran tumor")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.1f", fontsize=7)
    plt.tight_layout()
    fig.savefig(ea_dir / "fig_ap_vs_tumor_size.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. Retrieval examples
    rng = np.random.default_rng(SEED)
    example_rows = []
    for c in class_list:
        s = pq[pq["label"] == c]
        good = s[(s["p10"] == 1.0) & (s["ap"] >= s["ap"].quantile(0.75))]
        good_row = good.iloc[rng.integers(len(good))] if len(good) else s.sort_values("ap").iloc[-1]
        bad_row = s.sort_values(["p10", "ap"]).iloc[0]
        example_rows += [(c, "Berhasil", good_row), (c, "Gagal", bad_row)]

    n_show = 5
    fig, axes = plt.subplots(len(example_rows), n_show + 1, figsize=(2.0 * (n_show + 1), 2.15 * len(example_rows)))
    short_name = {c: c[:3] for c in class_list}
    for r, (c, kind, row) in enumerate(example_rows):
        qi = int(row["idx"])
        ax = axes[r, 0]
        ax.imshow(orig_np[qi], cmap="gray")
        ax.set_title(f"KUERI {short_name[c]} ({kind})\nAP={row['ap']*100:.1f}%  P@10={row['p10']*100:.0f}%", fontsize=8)
        for sp_ in ax.spines.values():
            sp_.set_edgecolor("#1f4e9c")
            sp_.set_linewidth(3)
        ax.set_xticks([])
        ax.set_yticks([])

        top_idx = [int(t) for t in row["top10_idx"].split()]
        for j in range(n_show):
            gi = top_idx[j]
            gl = class_list[labels_np[gi] - 1]
            ok = gl == c
            ax = axes[r, j + 1]
            ax.imshow(orig_np[gi], cmap="gray")
            ax.set_title(f"#{j+1} {short_name[gl]}", fontsize=8, color="green" if ok else "red")
            for sp_ in ax.spines.values():
                sp_.set_edgecolor("green" if ok else "red")
                sp_.set_linewidth(3)
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(ea_dir / "fig_retrieval_examples.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 5. t-SNE fold 1
    if tsne_payload is not None:
        qe, ql, qp10 = tsne_payload
        z_tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(qe)
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        tsne_colors = ["#C44E52", "#4C72B0", "#55A868"]
        for k, c in enumerate(class_list):
            m = ql == k
            ax.scatter(z_tsne[m, 0], z_tsne[m, 1], s=10, alpha=0.6, c=tsne_colors[k], label=c)
        fail_mask = qp10 < 0.5
        ax.scatter(
            z_tsne[fail_mask, 0], z_tsne[fail_mask, 1], s=40,
            facecolors="none", edgecolors="black", linewidths=0.9,
            label="Kueri gagal (P@10 < 50%)",
        )
        ax.set_title("t-SNE embedding kueri uji (lipatan 1)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(fontsize=8, loc="best")
        plt.tight_layout()
        fig.savefig(ea_dir / "fig_tsne.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # 6. Training curves fold 1
    if 1 in histories and histories[1]:
        h_df = pd.DataFrame(histories[1])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        axes[0].plot(h_df["epoch"], h_df["train_loss"], "o-", ms=3, label="Training")
        axes[0].plot(h_df["epoch"], h_df["val_loss"], "s-", ms=3, label="Validation")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Cross-entropy loss")
        axes[0].set_title("(a) Loss")
        axes[1].plot(h_df["epoch"], h_df["train_acc"] * 100, "o-", ms=3, label="Training")
        axes[1].plot(h_df["epoch"], h_df["val_acc"] * 100, "s-", ms=3, label="Validation")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Akurasi (%)")
        axes[1].set_title("(b) Akurasi")
        best_ep = int(h_df["val_loss"].idxmin()) + 1
        for a in axes:
            a.axvline(best_ep, color="gray", ls="--", lw=1)
            a.grid(alpha=0.3)
            a.legend()
        plt.tight_layout()
        fig.savefig(ea_dir / "fig_training_curves.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    return summary


def save_curator_reports(table3_df, table4_df, best_cfg, ea_summary, dedup_info, class_list, results_dir: Path):
    # 1. classification_report.csv (top-level /results/)
    report_df = table4_df.copy()
    if ea_summary is not None:
        prec_col, rec_col = [], []
        for cls_name in report_df["Kelas"]:
            if cls_name in ea_summary["per_class"]:
                pc = ea_summary["per_class"][cls_name]
                prec_col.append(f"{pc['cls_precision']*100:.2f}")
                rec_col.append(f"{pc['cls_recall']*100:.2f}")
            else:
                precs = [ea_summary["per_class"][c]["cls_precision"] * 100 for c in class_list]
                recs = [ea_summary["per_class"][c]["cls_recall"] * 100 for c in class_list]
                prec_col.append(f"{np.mean(precs):.2f}")
                rec_col.append(f"{np.mean(recs):.2f}")
        report_df["Cls_Precision (%)"] = prec_col
        report_df["Cls_Recall (%)"] = rec_col
    report_df.to_csv(results_dir / "classification_report.csv", index=False)

    # 2. confusion_matrix.png (top-level /results/)
    ea_conf = results_dir / "error_analysis" / "fig_confusion.png"
    if ea_conf.exists():
        shutil.copyfile(ea_conf, results_dir / "confusion_matrix.png")

    # 3. evaluation_metrics.txt (top-level /results/)
    br_idx = table3_df.index[
        (table3_df["Scenario"] == best_cfg["scenario"]) & (table3_df["Model"] == best_cfg["model"])
    ][0]
    br = table3_df.loc[br_idx]
    lines = [
        "=" * 72,
        "EVALUATION METRICS REPORT — CBMIR TUMOR OTAK (CE-MRI)",
        "=" * 72,
        f"Dataset slices (loaded / clean) : {dedup_info['n_loaded']} / {dedup_info['n_clean']}",
        f"Configurations evaluated        : {len(table3_df)}",
        f"Best configuration              : {best_cfg['scenario']} + {best_cfg['model']}",
        f"Best P@10 (%)                   : {br['P@10']}",
        f"Best mAP (%)                    : {br['mAP']}",
        f"Best mAP + Rocchio RF (%)       : {br['mAP+RF']}",
        f"Single-query latency (ms)       : {br['Time_ms']}",
    ]
    if ea_summary is not None:
        lines.append(f"Classification head accuracy    : {ea_summary['overall']['cls_acc']*100:.2f}%")
    lines += [
        "",
        "--- Ringkasan Seluruh Konfigurasi (5-Fold Patient-Level CV) ---",
        table3_df.to_string(index=False),
        "",
        f"--- Laporan Per Kelas ({best_cfg['scenario']} + {best_cfg['model']}) ---",
        report_df.to_string(index=False),
        "",
    ]
    (results_dir / "evaluation_metrics.txt").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Entrypoint Utama
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Code Ocean Offline Testing — CBMIR Tumor Otak")
    default_data = Path("/data") if Path("/data").exists() else Path("../../brain_tumor_data")
    default_results = Path("/results") if Path("/results").exists() else Path("../results")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=default_results)
    args = parser.parse_args()

    seed_everything(SEED)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        eval_bs = 256 if vram_gb >= 20 else 128
    else:
        eval_bs = 64

    print(f"Device: {device} | PyTorch: {torch.__version__} | eval_bs={eval_bs}", flush=True)
    class_names, class_list = load_class_labels(args.data_dir)

    search_roots = [
        args.models_dir,
        args.data_dir / "saved_models",
        args.data_dir / "models",
        args.data_dir,
        Path(__file__).resolve().parent.parent / "data" / "saved_models",
        Path("../../CBMIR_Results/saved_models"),
    ]
    ckpt_index = build_checkpoint_index(search_roots)
    print(f"Checkpoint .pth terdeteksi: {len(ckpt_index)}", flush=True)

    clean_df, labels_np, pids, fold_splits, val_pids_per_fold, orig_np, tensors, labels_t, dedup_info = load_and_prepare_dataset(
        args.data_dir, args.results_dir, device, class_names
    )

    all_results = []
    best_cfg = {"mAP": -1.0, "scenario": "", "model": "", "per_class_folds": None}
    ea_bundle = None

    for sc_name, tensor_key in SCENARIOS.items():
        x_t = tensors[tensor_key]
        for m_name, m_cls in MODEL_REGISTRY.items():
            ckpt_paths = [
                ckpt_index.get(f"Model_{SCENARIO_SLUG[sc_name]}_{m_name}_fold{fi + 1}.pth")
                for fi in range(len(fold_splits))
            ]
            if any(p is None for p in ckpt_paths):
                missing = [i + 1 for i, p in enumerate(ckpt_paths) if p is None]
                print(f"[SKIP] {sc_name} | {m_name} — fold belum lengkap (kurang fold {missing})", flush=True)
                continue

            print(f"\n{'='*60}\nTesting: {sc_name} | {m_name}\n{'='*60}", flush=True)
            per_query, fold_summary, histories = [], [], {}
            topk_conf = np.zeros((NUM_CLASSES, NUM_CLASSES))
            cls_conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
            tsne_payload = None

            fold_m, fold_pc = [], []
            for fi, (tr_idx, te_idx) in enumerate(fold_splits):
                seed_everything(SEED + fi)
                if val_pids_per_fold[fi] is not None:
                    val_mask = np.isin(pids[tr_idx], val_pids_per_fold[fi])
                    val_pos = np.where(val_mask)[0]
                    sub_pos = np.where(~val_mask)[0]
                else:
                    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED + fi)
                    sub_pos, val_pos = next(gss.split(np.arange(len(tr_idx)), groups=pids[tr_idx]))

                model, ckpt_meta = load_model_checkpoint(m_cls, ckpt_paths[fi], device)
                if "history" in ckpt_meta:
                    histories[fi + 1] = ckpt_meta["history"]

                g_emb, g_lab, _ = extract_embeddings(
                    model, x_t, labels_t, tr_idx, device, eval_bs, use_amp, amp_dtype, return_logits=True
                )
                q_emb, q_lab, q_logits = extract_embeddings(
                    model, x_t, labels_t, te_idx, device, eval_bs, use_amp, amp_dtype, return_logits=True
                )

                metrics, pc = evaluate_retrieval(q_emb, q_lab, g_emb, g_lab, device)

                sp = torch.as_tensor(sub_pos, device=device, dtype=torch.long)
                vp = torch.as_tensor(val_pos, device=device, dtype=torch.long)
                _, rf_params = grid_search_rf(g_emb[vp], g_lab[vp], g_emb[sp], g_lab[sp])
                metrics["mAP+RF"] = eval_with_rf(q_emb, q_lab, g_emb, g_lab, *rf_params)
                metrics["rf_params"] = rf_params

                fold_m.append(metrics)
                fold_pc.append(pc)
                print(
                    f"  Fold {fi+1}: P@10={metrics['P@10']:.4f} mAP={metrics['mAP']:.4f} "
                    f"mAP+RF={metrics['mAP+RF']:.4f} (RF={rf_params})",
                    flush=True,
                )

                ap, rel, ranked = ap_from_sims(q_emb @ g_emb.T, q_lab, g_lab, return_ranked=True)
                p10 = rel[:, :TOP_K].mean(1)
                q_rf = apply_rf_queries(q_emb, q_lab, g_emb, g_lab, *rf_params)
                ap_rf, rel_rf, _ = ap_from_sims(q_rf @ g_emb.T, q_lab, g_lab, return_ranked=True)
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
                        "label": class_list[q_lab_np[i]],
                        "ap": ap[i].item(),
                        "ap_rf": ap_rf[i].item(),
                        "p10": p10[i].item(),
                        "p10_rf": rel_rf[i, :TOP_K].mean().item(),
                        "cls_pred": class_list[pred[i]],
                        "top10_idx": " ".join(str(int(tr_idx[j])) for j in top_idx_local[i]),
                        "top10_lab": " ".join(class_list[l] for l in top_lab[i]),
                        "tumor_area_pct": clean_df.loc[te_idx[i], "tumor_area_pct"],
                        "tumor_cy": clean_df.loc[te_idx[i], "tumor_cy"],
                        "tumor_cx": clean_df.loc[te_idx[i], "tumor_cx"],
                    })
                fold_summary.append({
                    "fold": fi + 1,
                    "n_query": len(te_idx),
                    "n_gallery": len(tr_idx),
                    "epochs": len(histories.get(fi + 1, [])),
                    "mAP": ap.mean().item(),
                    "P@10": p10.mean().item(),
                    "mAP_RF": ap_rf.mean().item(),
                    "cls_acc": float((pred == q_lab_np).mean()),
                    "rf_params": rf_params,
                })
                if fi == 0:
                    tsne_payload = (q_emb.cpu().numpy(), q_lab_np, p10.cpu().numpy())

                del model, g_emb, q_emb
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            row = {"Scenario": sc_name, "Model": m_name, "Embed_Dim": EMBED_DIMS[m_name]}
            for k in ["P@5", "P@10", "P@20", "R@10", "F1@10", "mAP", "mAP+RF"]:
                vals = [fm[k] for fm in fold_m]
                row[k] = f"{np.mean(vals)*100:.2f}±{np.std(vals)*100:.2f}"
                row[f"{k}_mean"] = np.mean(vals)
                row[f"{k}_std"] = np.std(vals)
            row["Time_ms"] = f"{np.mean([fm['time_ms'] for fm in fold_m]):.3f}"
            all_results.append(row)

            if row["mAP_mean"] > best_cfg["mAP"]:
                best_cfg.update({
                    "mAP": row["mAP_mean"],
                    "scenario": sc_name,
                    "model": m_name,
                    "per_class_folds": fold_pc,
                })
                ea_bundle = (per_query, fold_summary, histories, topk_conf, cls_conf, tsne_payload)

            print(f"  Avg: P@10={row['P@10']}, mAP={row['mAP']}, mAP+RF={row['mAP+RF']}", flush=True)

    if not all_results:
        raise RuntimeError(
            "Tidak ada konfigurasi 5-fold lengkap yang ditemukan! "
            "Pastikan file Model_Skenario*_fold1..5.pth telah diunggah ke /data/saved_models/ Code Ocean."
        )

    results_df = pd.DataFrame(all_results)
    table3_df, table4_df = save_main_tables_and_figures(results_df, best_cfg, class_list, args.results_dir)

    ea_summary = None
    if ea_bundle is not None:
        ea_summary = save_error_analysis(
            *ea_bundle, clean_df, labels_np, orig_np, dedup_info, class_list, args.results_dir / "error_analysis"
        )
        print(f"Error analysis saved to {args.results_dir / 'error_analysis'}", flush=True)

    save_curator_reports(table3_df, table4_df, best_cfg, ea_summary, dedup_info, class_list, args.results_dir)

    print("\n" + "=" * 60, flush=True)
    print(f"CODE OCEAN TESTING COMPLETE | Best: {best_cfg['scenario']} + {best_cfg['model']} (mAP={best_cfg['mAP']*100:.2f}%)", flush=True)
    print(f"All outputs saved to: {args.results_dir.resolve()}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
