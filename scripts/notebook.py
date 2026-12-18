# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "imagehash==4.3.2",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # 🧠 CBMIR Tumor Otak pada CE-MRI

    **Sistem Content-Based Medical Image Retrieval** menggunakan Deep Learning

    - Dataset: CE-MRI T1-weighted (3.064 irisan, 233 pasien, 3 kelas tumor)
    - Model: EfficientNet-B0, ResNet50, DenseNet121
    - Pipeline: Fine-tuning → Embedding GAP → Cosine Retrieval → Rocchio RF

    **Optimasi GPU (RTX PRO 6000 / Blackwell):** seluruh gambar dimuat sekali ke VRAM,
    augmentasi dilakukan di GPU, training memakai bf16 autocast + channels_last,
    dan evaluasi retrieval divektorisasi di GPU.

    **Protokol evaluasi:** early stopping dan tuning Rocchio memakai *validation split
    berbasis pasien* yang diambil dari data train, sehingga fold test tidak ikut
    mempengaruhi pemilihan model maupun hyperparameter.

    ---
    """)
    return


@app.cell
def _():
    import os
    import math
    import time
    import pickle
    import random
    import zipfile
    import warnings
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from PIL import Image as PILImage

    import h5py
    import scipy.io as sio
    import cv2
    import imagehash

    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    import torch.optim as optim
    import torchvision.models as models
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit

    warnings.filterwarnings("ignore")

    # ---- Reproducibility ----
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # ---- Device & GPU performance flags ----
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP = DEVICE.type == "cuda"          # bf16 autocast (Ampere/Hopper/Blackwell)
    if DEVICE.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        # benchmark=True -> autotune konvolusi tercepat (hasil tidak bit-exact reproducible)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    # ---- Config ----
    DATA_DIR = Path("./brain_tumor_data")
    RESULTS_DIR = Path("./CBMIR_Results")
    CACHE_DIR = RESULTS_DIR / "cache"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    USE_CACHE = True        # lanjutkan eksperimen yang terputus (hapus CBMIR_Results/cache untuk mengulang)
    CLASS_NAMES = {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}
    CLASS_LIST = ["Meningioma", "Glioma", "Pituitary"]
    IMG_SIZE = 224
    BATCH_SIZE = 128        # VRAM 96GB: aman dinaikkan lagi (256) bila ingin lebih cepat
    NUM_EPOCHS = 50
    LR = 1e-4
    PATIENCE = 7
    NUM_CLASSES = 3
    DROPOUT = 0.5
    VAL_FRAC = 0.15         # porsi pasien dari train-fold untuk validasi

    # ---- Diagnostik GPU ----
    print(f"PyTorch {torch.__version__} | CUDA build: {torch.version.cuda}")
    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        _props = torch.cuda.get_device_properties(0)
        _cap = torch.cuda.get_device_capability(0)
        _arch = f"sm_{_cap[0]}{_cap[1]}"
        print(f"GPU: {torch.cuda.get_device_name(0)} | compute capability {_cap[0]}.{_cap[1]} ({_arch})")
        print(f"VRAM: {_props.total_memory / 1e9:.1f} GB")
        print(f"bf16 didukung: {torch.cuda.is_bf16_supported()}")
        if _arch not in torch.cuda.get_arch_list():
            print(
                f"⚠️  Build PyTorch ini tidak punya kernel native untuk {_arch}. "
                "GPU Blackwell (RTX PRO 6000) butuh PyTorch >= 2.7 dengan CUDA 12.8+, mis.: "
                "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
            )
    else:
        print("⚠️  CUDA tidak terdeteksi — training akan sangat lambat di CPU.")
    return (
        BATCH_SIZE,
        CACHE_DIR,
        CLASS_LIST,
        CLASS_NAMES,
        DATA_DIR,
        DEVICE,
        DROPOUT,
        Fn,
        GroupKFold,
        GroupShuffleSplit,
        IMG_SIZE,
        LR,
        NUM_CLASSES,
        NUM_EPOCHS,
        PATIENCE,
        PILImage,
        RESULTS_DIR,
        SEED,
        USE_AMP,
        USE_CACHE,
        VAL_FRAC,
        cv2,
        h5py,
        imagehash,
        math,
        models,
        nn,
        np,
        optim,
        pd,
        pickle,
        plt,
        sns,
        time,
        torch,
        zipfile,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## ⬇️ Download Dataset dari Figshare
    """)
    return


@app.cell
def _(DATA_DIR, zipfile):
    import urllib.request

    FIGSHARE_URL = "https://ndownloader.figshare.com/articles/1512427/versions/5"
    main_zip = DATA_DIR / "brainTumorDataPublic.zip"

    mat_files_found = sorted(DATA_DIR.rglob("*.mat"))

    if len(mat_files_found) < 3000:
        if not main_zip.exists():
            print(f"Downloading from {FIGSHARE_URL}...")
            _part = main_zip.with_suffix(".zip.part")
            urllib.request.urlretrieve(FIGSHARE_URL, str(_part))
            _part.rename(main_zip)  # rename hanya setelah download selesai
            print(f"Downloaded: {main_zip.stat().st_size / 1e6:.1f} MB")

        print("Extracting main zip...")
        with zipfile.ZipFile(str(main_zip), "r") as _zf:
            _zf.extractall(str(DATA_DIR))

        for _sz in sorted(DATA_DIR.rglob("*.zip")):
            if _sz == main_zip:
                continue
            try:
                print(f"Extracting {_sz.name}...")
                with zipfile.ZipFile(str(_sz), "r") as _zf2:
                    _zf2.extractall(str(DATA_DIR))
            except zipfile.BadZipFile:
                pass

        mat_files_found = sorted(DATA_DIR.rglob("*.mat"))

    all_mat_paths = [str(_p) for _p in mat_files_found]
    print(f"Total .mat files: {len(all_mat_paths)}")
    return (all_mat_paths,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 🔍 Memuat dan Mengeksplorasi Dataset
    """)
    return


@app.cell
def _(CLASS_NAMES, all_mat_paths, h5py, np, pd):
    _records = []
    raw_images = []  # gambar mentah (dtype asli), index sejajar dengan dataset_df
    for _fpath in all_mat_paths:
        try:
            with h5py.File(_fpath, "r") as _f:
                _cj = _f["cjdata"]
                _records.append({
                    "path": _fpath,
                    "label": int(_cj["label"][0, 0]),
                    "pid": "".join(chr(int(_c)) for _c in _cj["PID"][:].flatten()).strip(),
                })
                raw_images.append(np.array(_cj["image"][:]).T)
        except Exception as _e:
            print(f"Error: {_fpath}: {_e}")

    dataset_df = pd.DataFrame(_records)
    print(f"Loaded: {len(dataset_df)} samples")
    for _lbl, _name in CLASS_NAMES.items():
        _subset = dataset_df[dataset_df["label"] == _lbl]
        print(f"  {_name}: {len(_subset)} slices, {_subset['pid'].nunique()} patients")
    print(f"Total patients: {dataset_df['pid'].nunique()}")

    return dataset_df, raw_images


@app.cell
def _(CLASS_NAMES, RESULTS_DIR, dataset_df, plt, raw_images):
    fig_samples, _axes = plt.subplots(1, 3, figsize=(12, 4))
    for _k, _lbl in enumerate([1, 2, 3]):
        _pos = dataset_df.index[dataset_df["label"] == _lbl][0]
        _axes[_k].imshow(raw_images[_pos], cmap="gray")
        _axes[_k].set_title(CLASS_NAMES[_lbl])
        _axes[_k].axis("off")
    plt.suptitle("Contoh Gambar per Kelas")
    plt.tight_layout()
    fig_samples.savefig(str(RESULTS_DIR / "sample_images.png"), dpi=150, bbox_inches="tight")
    fig_samples
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 🔎 Deteksi Duplikat (Perceptual Hashing)
    """)
    return


@app.cell
def _(PILImage, dataset_df, imagehash, np, raw_images):
    print("Computing perceptual hashes...")
    _hashes = []
    for _im in raw_images:
        _f = _im.astype(np.float64)
        _u8 = ((_f - _f.min()) / (_f.max() - _f.min() + 1e-8) * 255).astype(np.uint8)
        _hashes.append(str(imagehash.phash(PILImage.fromarray(_u8), hash_size=16)))

    df_hashed = dataset_df.copy()
    df_hashed["phash"] = _hashes
    df_hashed["src_idx"] = np.arange(len(df_hashed))  # posisi di raw_images

    # Remove cross-patient duplicates (keep first)
    _seen = {}
    _remove_idx = []
    for _i, _row in df_hashed.iterrows():
        _h = _row["phash"]
        if _h in _seen:
            if _row["pid"] != _seen[_h]:
                _remove_idx.append(_i)
        else:
            _seen[_h] = _row["pid"]

    if _remove_idx:
        print(f"Removing {len(_remove_idx)} cross-patient near-duplicates")
        clean_df = df_hashed.drop(_remove_idx).reset_index(drop=True)
    else:
        print("No cross-patient duplicates found.")
        clean_df = df_hashed.reset_index(drop=True)

    print(f"Dataset after dedup: {len(clean_df)} samples, {clean_df['pid'].nunique()} patients")
    return (clean_df,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 📂 5-Fold Cross-Validation (Berbasis Pasien)
    """)
    return


@app.cell
def _(GroupKFold, clean_df, np):
    _gkf = GroupKFold(n_splits=5)
    _labels = clean_df["label"].values
    _pids = clean_df["pid"].values

    fold_splits = []
    for _fold_i, (_tr, _te) in enumerate(_gkf.split(np.arange(len(clean_df)), _labels, _pids)):
        _train_pids = set(_pids[_tr])
        _test_pids = set(_pids[_te])
        assert len(_train_pids & _test_pids) == 0, "Patient leak!"
        fold_splits.append((_tr, _te))
        print(f"Fold {_fold_i+1}: train={len(_tr)} ({len(_train_pids)} pat), "
              f"test={len(_te)} ({len(_test_pids)} pat)")
    return (fold_splits,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 🗂️ Data Pipeline (GPU-resident)

    **3 Skenario:**
    1. Original — resize + normalisasi ImageNet
    2. Augmentasi — + flip, rotasi, zoom, brightness/contrast (dijalankan di GPU)
    3. Preprocessing + Augmentasi — crop, CLAHE, percentile clip, lalu augmentasi

    Semua gambar di-resize ke 224×224 **sekali** dan disimpan sebagai tensor uint8 di VRAM,
    sehingga tidak ada lagi pembacaan `.mat` / DataLoader worker per epoch.
    """)
    return


@app.cell
def _(cv2, np):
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
            img = img[max(0, y - pad):min(img.shape[0], y + h + pad),
                      max(0, x - pad):min(img.shape[1], x + w + pad)]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        return img

    print("preprocess_s3 ready.")
    return (preprocess_s3,)


@app.cell
def _(DEVICE, IMG_SIZE, clean_df, cv2, np, preprocess_s3, raw_images, torch):
    def _minmax_u8(image):
        f = image.astype(np.float64)
        return ((f - f.min()) / (f.max() - f.min() + 1e-8) * 255).astype(np.uint8)

    def _resize(u8):
        interp = cv2.INTER_AREA if max(u8.shape) > IMG_SIZE else cv2.INTER_LINEAR
        return cv2.resize(u8, (IMG_SIZE, IMG_SIZE), interpolation=interp)

    print("Menyiapkan tensor gambar (original & preprocessed)...")
    _orig, _prep = [], []
    _n = len(clean_df)
    for _i, _src in enumerate(clean_df["src_idx"].values):
        _raw = raw_images[_src]
        _orig.append(_resize(_minmax_u8(_raw)))
        _prep.append(_resize(preprocess_s3(_raw)))
        if (_i + 1) % 500 == 0 or _i == _n - 1:
            print(f"  {_i + 1}/{_n} images processed")

    GPU_X = {
        "original": torch.from_numpy(np.stack(_orig)).to(DEVICE),
        "preprocessed": torch.from_numpy(np.stack(_prep)).to(DEVICE),
    }
    GPU_Y = torch.from_numpy((clean_df["label"].values - 1).astype(np.int64)).to(DEVICE)
    print(f"GPU_X: {tuple(GPU_X['original'].shape)} uint8 x2 | "
          f"{sum(v.numel() for v in GPU_X.values()) / 1e6:.0f} MB di {DEVICE}")

    return GPU_X, GPU_Y


@app.cell
def _(DEVICE, Fn, math, torch):
    IMAGENET_MEAN_T = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    IMAGENET_STD_T = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

    def prepare_batch(xb_u8, augment):
        """uint8 (B,H,W) -> float normalized (B,3,H,W), channels_last. Augmentasi di GPU."""
        x = xb_u8.float().div_(255.0).unsqueeze(1)
        if augment:
            B = x.size(0)
            ang = (torch.rand(B, device=DEVICE) * 2 - 1) * (15 * math.pi / 180)   # rotasi ±15°
            sc = 0.9 + 0.2 * torch.rand(B, device=DEVICE)                          # zoom 0.9–1.1
            flip = 1.0 - 2.0 * (torch.rand(B, device=DEVICE) < 0.5).float()        # hflip p=0.5
            cos, sin = torch.cos(ang), torch.sin(ang)
            theta = torch.zeros(B, 2, 3, device=DEVICE)
            theta[:, 0, 0] = cos * flip / sc
            theta[:, 0, 1] = -sin / sc
            theta[:, 1, 0] = sin * flip / sc
            theta[:, 1, 1] = cos / sc
            grid = Fn.affine_grid(theta, list(x.shape), align_corners=False)
            x = Fn.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            # ColorJitter(brightness=0.2, contrast=0.2)
            b = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=DEVICE)
            x = (x * b).clamp_(0, 1)
            c = 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=DEVICE)
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            x = ((x - m) * c + m).clamp_(0, 1)
        x = x.expand(-1, 3, -1, -1)
        x = (x - IMAGENET_MEAN_T) / IMAGENET_STD_T
        return x.contiguous(memory_format=torch.channels_last)

    def iterate_batches(X, Y, idx, batch_size, shuffle, augment):
        idx_t = torch.as_tensor(idx, device=DEVICE, dtype=torch.long)
        if shuffle:
            idx_t = idx_t[torch.randperm(len(idx_t), device=DEVICE)]
        for s in range(0, len(idx_t), batch_size):
            b = idx_t[s:s + batch_size]
            if shuffle and len(b) < 2:   # BatchNorm butuh batch >= 2
                continue
            yield prepare_batch(X[b], augment), Y[b], b

    print("GPU batch pipeline ready.")
    return (iterate_batches,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 🏗️ Definisi Model

    | Model | Embedding | Trainable |
    |-------|-----------|-----------|
    | EfficientNet-B0 | 1280-dim | Blocks 6-8 |
    | ResNet50 | 2048-dim | Layer4 |
    | DenseNet121 | 1024-dim | DenseBlock4 |

    Layer BatchNorm pada bagian yang dibekukan dikunci ke mode `eval()` selama training.
    """)
    return


@app.cell
def _(DROPOUT, NUM_CLASSES, models, nn):
    class EfficientNetB0(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            self.features = base.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.embed_dim = 1280
            self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(1280, NUM_CLASSES))
            for i, block in enumerate(self.features):
                if i < 6:
                    for p in block.parameters():
                        p.requires_grad = False

        def forward(self, x):
            x = self.pool(self.features(x)).flatten(1)
            return self.classifier(x), x

    class ResNet50Model(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            self.embed_dim = 2048
            self.backbone = nn.Sequential(
                base.conv1, base.bn1, base.relu, base.maxpool,
                base.layer1, base.layer2, base.layer3,
            )
            self.layer4 = base.layer4
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2048, NUM_CLASSES))
            for p in self.backbone.parameters():
                p.requires_grad = False

        def forward(self, x):
            x = self.pool(self.layer4(self.backbone(x))).flatten(1)
            return self.classifier(x), x

    class DenseNet121Model(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
            self.embed_dim = 1024
            self.features = base.features
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(1024, NUM_CLASSES))
            for name, param in self.features.named_parameters():
                if "denseblock4" not in name and "norm5" not in name:
                    param.requires_grad = False

        def forward(self, x):
            x = self.pool(nn.functional.relu(self.features(x), inplace=False)).flatten(1)
            return self.classifier(x), x

    MODEL_REGISTRY = {
        "EfficientNet-B0": EfficientNetB0,
        "ResNet50": ResNet50Model,
        "DenseNet121": DenseNet121Model,
    }
    EMBED_DIMS = {"EfficientNet-B0": 1280, "ResNet50": 2048, "DenseNet121": 1024}

    print("Models defined: EfficientNet-B0, ResNet50, DenseNet121")
    return EMBED_DIMS, MODEL_REGISTRY


@app.cell
def _(
    BATCH_SIZE,
    DEVICE,
    LR,
    NUM_EPOCHS,
    PATIENCE,
    USE_AMP,
    iterate_batches,
    nn,
    optim,
    torch,
):
    def set_train_mode(model):
        """model.train(), tapi BatchNorm yang seluruh parameternya beku tetap eval()."""
        model.train()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                if not any(p.requires_grad for p in m.parameters()):
                    m.eval()

    def train_model(model, X, Y, train_idx, val_idx, augment):
        model = model.to(DEVICE).to(memory_format=torch.channels_last)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

        best_loss = float("inf")
        best_state = None
        no_improve = 0

        for epoch in range(NUM_EPOCHS):
            # ---- train ----
            set_train_mode(model)
            run_loss = torch.zeros((), device=DEVICE)
            correct = torch.zeros((), device=DEVICE)
            total = 0
            for imgs, labels, _ in iterate_batches(X, Y, train_idx, BATCH_SIZE, True, augment):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_AMP):
                    out, _emb = model(imgs)
                loss = criterion(out.float(), labels)
                loss.backward()
                optimizer.step()
                run_loss += loss.detach() * imgs.size(0)
                correct += out.argmax(1).eq(labels).sum()
                total += labels.size(0)
            t_loss = run_loss.item() / total
            t_acc = correct.item() / total

            # ---- validation (split pasien dari train-fold; BUKAN fold test) ----
            model.eval()
            v_loss_t = torch.zeros((), device=DEVICE)
            v_correct = torch.zeros((), device=DEVICE)
            v_total = 0
            with torch.no_grad():
                for imgs, labels, _ in iterate_batches(X, Y, val_idx, BATCH_SIZE * 2, False, False):
                    with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_AMP):
                        out, _emb = model(imgs)
                    v_loss_t += criterion(out.float(), labels) * imgs.size(0)
                    v_correct += out.argmax(1).eq(labels).sum()
                    v_total += labels.size(0)
            v_loss = v_loss_t.item() / v_total
            v_acc = v_correct.item() / v_total

            scheduler.step(v_loss)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}: t_loss={t_loss:.4f} t_acc={t_acc:.4f} "
                      f"v_loss={v_loss:.4f} v_acc={v_acc:.4f}")

            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    print(f"  Early stop at epoch {epoch+1}")
                    break

        if best_state:
            model.load_state_dict(best_state)
        return model

    print("Training function ready (bf16 autocast, channels_last, GPU aug).")
    return (train_model,)


@app.cell
def _(BATCH_SIZE, DEVICE, Fn, USE_AMP, iterate_batches, torch):
    def extract_embeddings(model, X, Y, idx):
        """Return (emb L2-normalized float32 [N,D], labels [N]) — keduanya di GPU, urutan = idx."""
        model.eval()
        model.to(DEVICE)
        embs = []
        with torch.no_grad():
            for imgs, _labels, _b in iterate_batches(X, Y, idx, BATCH_SIZE * 2, False, False):
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=USE_AMP):
                    _out, emb = model(imgs)
                embs.append(Fn.normalize(emb.float(), p=2, dim=1))
        idx_t = torch.as_tensor(idx, device=DEVICE, dtype=torch.long)
        return torch.cat(embs), Y[idx_t]

    print("Embedding extraction ready.")
    return (extract_embeddings,)


@app.cell
def _(DEVICE, time, torch):
    def ap_from_sims(sims, q_labels, g_labels):
        """AP per query dari matriks similarity [Q,G]."""
        ranked = torch.argsort(sims, dim=1, descending=True)
        rel = (g_labels[ranked] == q_labels[:, None]).float()
        cum = rel.cumsum(dim=1)
        ranks = torch.arange(1, rel.size(1) + 1, device=rel.device, dtype=rel.dtype)
        ap = ((cum / ranks) * rel).sum(1) / rel.sum(1).clamp(min=1)
        return ap, rel

    def single_query_latency_ms(q, g, n=100):
        """Latensi retrieval per-query (1 query -> similarity + sort seluruh gallery)."""
        n = min(n, len(q))
        for i in range(min(5, n)):  # warm-up
            torch.argsort(g @ q[i], descending=True)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(n):
            torch.argsort(g @ q[i], descending=True)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1000

    def evaluate_retrieval(q_embs, q_labels, g_embs, g_labels):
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
            "time_ms": single_query_latency_ms(q_embs, g_embs),
        }

        per_class = {}
        for c in range(3):
            mask = q_labels == c
            if mask.any():
                per_class[c] = {"p10": p10[mask].mean().item(), "r10": r10[mask].mean().item(),
                                "f1_10": f1[mask].mean().item(), "ap": ap[mask].mean().item()}
            else:
                per_class[c] = {"p10": 0.0, "r10": 0.0, "f1_10": 0.0, "ap": 0.0}
        return metrics, per_class

    print("Retrieval & evaluation functions ready (GPU, vectorized).")
    return ap_from_sims, evaluate_retrieval


@app.cell
def _(mo):
    mo.md(r"""
    ## 🔄 Rocchio Relevance Feedback

    **q' = α·q + β·mean(R) − γ·mean(N)**

    Feedback disimulasikan dengan ground truth labels.
    Parameter (β, γ, jumlah iterasi) dipilih lewat grid search pada **validation queries**
    (split pasien dari train-fold), lalu diterapkan ke query fold test.
    """)
    return


@app.cell
def _(ap_from_sims):
    def rocchio_batch(q, g, g_labels, q_labels, alpha, beta, gamma, top_k=10):
        sims = q @ g.T
        top = sims.topk(top_k, dim=1).indices                  # [Q,k]
        top_embs = g[top]                                      # [Q,k,D]
        rel = (g_labels[top] == q_labels[:, None]).float().unsqueeze(-1)
        nrel = 1.0 - rel
        rel_mean = (top_embs * rel).sum(1) / rel.sum(1).clamp(min=1)    # 0 bila tak ada relevan
        nrel_mean = (top_embs * nrel).sum(1) / nrel.sum(1).clamp(min=1)
        q_new = alpha * q + beta * rel_mean - gamma * nrel_mean
        return q_new / q_new.norm(dim=1, keepdim=True).clamp(min=1e-12)

    def eval_with_rf(q_embs, q_labels, g_embs, g_labels, alpha, beta, gamma, n_iter, top_k=10):
        q = q_embs.clone()
        for _ in range(n_iter):
            q = rocchio_batch(q, g_embs, g_labels, q_labels, alpha, beta, gamma, top_k)
        ap, _rel = ap_from_sims(q @ g_embs.T, q_labels, g_labels)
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

    print("Rocchio RF ready (batched on GPU).")
    return eval_with_rf, grid_search_rf


@app.cell
def _(mo):
    mo.md(r"""
    ## 🚀 Eksperimen Utama

    3 skenario × 3 model × 5 fold = **45 training runs**

    Hasil tiap (skenario, model) di-cache ke `CBMIR_Results/cache/`, jadi jika sesi terputus,
    jalankan ulang cell ini dan eksperimen yang sudah selesai akan dilewati.
    """)
    return


@app.cell
def _(
    CACHE_DIR,
    DEVICE,
    EMBED_DIMS,
    GPU_X,
    GPU_Y,
    GroupShuffleSplit,
    MODEL_REGISTRY,
    SEED,
    USE_CACHE,
    VAL_FRAC,
    clean_df,
    eval_with_rf,
    evaluate_retrieval,
    extract_embeddings,
    fold_splits,
    grid_search_rf,
    np,
    pd,
    pickle,
    torch,
    train_model,
):
    def run_all():
        scenarios = {
            "Original": {"scenario": "original", "aug": False},
            "Augmentation": {"scenario": "original", "aug": True},
            "Preprocess+Aug": {"scenario": "preprocessed", "aug": True},
        }
        pids = clean_df["pid"].values
        all_results, all_per_class = [], {}
        best = {"mAP": 0, "scenario": "", "model": "", "per_class_folds": None}

        for sc_name, sc_cfg in scenarios.items():
            X = GPU_X[sc_cfg["scenario"]]
            for m_name, MClass in MODEL_REGISTRY.items():
                print(f"\n{'='*60}\n{sc_name} | {m_name}\n{'='*60}")
                cache_f = CACHE_DIR / f"{sc_name}__{m_name}.pkl".replace("+", "_")

                if USE_CACHE and cache_f.exists():
                    with open(cache_f, "rb") as fh:
                        row, fold_pc = pickle.load(fh)
                    print(f"  (cache) dilewati: mAP={row['mAP']}")
                else:
                    fold_m, fold_pc = [], []
                    for fi, (tr_idx, te_idx) in enumerate(fold_splits):
                        print(f"\n  Fold {fi+1}/5")
                        torch.manual_seed(SEED + fi)
                        np.random.seed(SEED + fi)

                        # Validation split berbasis pasien dari train-fold
                        gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED + fi)
                        sub_pos, val_pos = next(gss.split(np.arange(len(tr_idx)), groups=pids[tr_idx]))
                        assert not (set(pids[tr_idx[sub_pos]]) & set(pids[tr_idx[val_pos]])), "Val leak!"
                        sub_idx, val_idx = tr_idx[sub_pos], tr_idx[val_pos]

                        model = train_model(MClass(), X, GPU_Y, sub_idx, val_idx, sc_cfg["aug"])

                        print("  Extracting embeddings...")
                        g_emb, g_lab = extract_embeddings(model, X, GPU_Y, tr_idx)   # gallery = seluruh train-fold
                        q_emb, q_lab = extract_embeddings(model, X, GPU_Y, te_idx)   # query = fold test

                        print("  Evaluating retrieval...")
                        metrics, pc = evaluate_retrieval(q_emb, q_lab, g_emb, g_lab)

                        print("  Rocchio RF grid search (validation queries)...")
                        sp = torch.as_tensor(sub_pos, device=DEVICE, dtype=torch.long)
                        vp = torch.as_tensor(val_pos, device=DEVICE, dtype=torch.long)
                        val_map, rf_params = grid_search_rf(g_emb[vp], g_lab[vp], g_emb[sp], g_lab[sp])
                        metrics["mAP+RF"] = eval_with_rf(q_emb, q_lab, g_emb, g_lab, *rf_params)
                        metrics["rf_params"] = rf_params

                        fold_m.append(metrics)
                        fold_pc.append(pc)
                        print(f"  → P@10={metrics['P@10']:.4f} mAP={metrics['mAP']:.4f} "
                              f"mAP+RF={metrics['mAP+RF']:.4f} (RF params α,β,γ,iter={rf_params})")

                        del model, g_emb, q_emb
                        if DEVICE.type == "cuda":
                            torch.cuda.empty_cache()

                    row = {"Scenario": sc_name, "Model": m_name, "Embed_Dim": EMBED_DIMS[m_name]}
                    for k in ["P@5", "P@10", "P@20", "R@10", "F1@10", "mAP", "mAP+RF"]:
                        vals = [fm[k] for fm in fold_m]
                        row[k] = f"{np.mean(vals)*100:.2f}±{np.std(vals)*100:.2f}"
                        row[f"{k}_mean"] = np.mean(vals)
                        row[f"{k}_std"] = np.std(vals)
                    row["Time_ms"] = f"{np.mean([fm['time_ms'] for fm in fold_m]):.3f}"
                    with open(cache_f, "wb") as fh:
                        pickle.dump((row, fold_pc), fh)

                all_results.append(row)
                all_per_class[(sc_name, m_name)] = fold_pc
                if row["mAP_mean"] > best["mAP"]:
                    best.update({"mAP": row["mAP_mean"], "scenario": sc_name,
                                 "model": m_name, "per_class_folds": fold_pc})
                print(f"\n  Avg: P@10={row['P@10']}, mAP={row['mAP']}, mAP+RF={row['mAP+RF']}")

        return pd.DataFrame(all_results), all_per_class, best, scenarios

    results_df, all_per_class, best_cfg, SCENARIOS = run_all()
    print(f"\n\n=== ALL {len(results_df)} EXPERIMENTS COMPLETE ===")
    return best_cfg, results_df


@app.cell
def _(RESULTS_DIR, mo, results_df):
    display_cols = ["Scenario", "Model", "Embed_Dim",
                    "P@5", "P@10", "P@20", "R@10", "F1@10", "mAP", "mAP+RF", "Time_ms"]
    table3 = results_df[display_cols].copy()
    table3.to_csv(str(RESULTS_DIR / "table3_results.csv"), index=False)
    print("Table 3 saved.")
    try:
        _t3_md = table3.to_markdown(index=False)
    except ImportError:  # paket 'tabulate' belum terpasang
        _t3_md = "```\n" + table3.to_string(index=False) + "\n```"
    mo.md(f"## 📊 Tabel 3: Hasil Retrieval\n\n{_t3_md}")
    return


@app.cell
def _(CLASS_LIST, RESULTS_DIR, best_cfg, mo, np, pd):
    print(f"Best: {best_cfg['scenario']} + {best_cfg['model']} (mAP={best_cfg['mAP']*100:.2f}%)")
    _pf = best_cfg["per_class_folds"]
    _cols = {"p10": "P@10 (%)", "r10": "R@10 (%)", "f1_10": "F1@10 (%)", "ap": "AP (%)"}

    _t4_rows = []
    for _ci, _cn in enumerate(CLASS_LIST):
        _r = {"Kelas": _cn}
        for _k, _col in _cols.items():
            _v = [fold[_ci][_k] for fold in _pf]
            _r[_col] = f"{np.mean(_v)*100:.2f}±{np.std(_v)*100:.2f}"
        _t4_rows.append(_r)

    _macro = {"Kelas": "Macro Avg"}
    for _col in _cols.values():
        _macro[_col] = f"{np.mean([float(_r2[_col].split('±')[0]) for _r2 in _t4_rows]):.2f}"
    _t4_rows.append(_macro)

    table4 = pd.DataFrame(_t4_rows)
    table4.to_csv(str(RESULTS_DIR / "table4_per_class.csv"), index=False)
    print("Table 4 saved.")
    try:
        _t4_md = table4.to_markdown(index=False)
    except ImportError:
        _t4_md = "```\n" + table4.to_string(index=False) + "\n```"
    mo.md(f"## 📊 Tabel 4: Per-Kelas ({best_cfg['scenario']} + {best_cfg['model']})\n\n{_t4_md}")
    return


@app.cell
def _(RESULTS_DIR, mo, pd, results_df):
    _sota = [
        {"Metode": "Yang et al. (2012) [16]", "mAP (%)": "87.30", "P@10 (%)": "89.30"},
        {"Metode": "Huang et al. (2012) [15]", "mAP (%)": "91.00", "P@10 (%)": "91.70"},
        {"Metode": "Huang et al. (2014) [17]", "mAP (%)": "91.80", "P@10 (%)": "93.10"},
        {"Metode": "Cheng et al. (2016) [18]", "mAP (%)": "94.80", "P@10 (%)": "—"},
        {"Metode": "Lee et al. (2026) [3]", "mAP (%)": "89.16", "P@10 (%)": "94.08"},
    ]
    _br = results_df.loc[results_df["mAP_mean"].idxmax()]
    _sota.append({"Metode": f"Ours ({_br['Model']}, {_br['Scenario']})",
                  "mAP (%)": f"{_br['mAP_mean']*100:.2f}", "P@10 (%)": f"{_br['P@10_mean']*100:.2f}"})
    _sota.append({"Metode": "Ours + Rocchio RF",
                  "mAP (%)": f"{_br['mAP+RF_mean']*100:.2f}", "P@10 (%)": "—"})
    table5 = pd.DataFrame(_sota)
    table5.to_csv(str(RESULTS_DIR / "table5_sota.csv"), index=False)
    print("Table 5 saved.")
    try:
        _t5_md = table5.to_markdown(index=False)
    except ImportError:
        _t5_md = "```\n" + table5.to_string(index=False) + "\n```"
    mo.md(f"## 📊 Tabel 5: Perbandingan SOTA\n\n{_t5_md}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 📈 Visualisasi Hasil
    """)
    return


@app.cell
def _(RESULTS_DIR, mo, np, plt, results_df, sns):
    # 1. mAP grouped bar
    fig1, _ax1 = plt.subplots(figsize=(10, 6))
    _scenarios = results_df["Scenario"].unique()
    _model_list = results_df["Model"].unique()
    _x = np.arange(len(_scenarios))
    _w = 0.25
    for _k, _m in enumerate(_model_list):
        _vals = [results_df[(results_df["Scenario"] == _s) & (results_df["Model"] == _m)]["mAP_mean"].values[0] * 100
                 for _s in _scenarios]
        _ax1.bar(_x + _k * _w, _vals, _w, label=_m)
    _ax1.set_xticks(_x + _w)
    _ax1.set_xticklabels(_scenarios)
    _ax1.set_ylabel("mAP (%)")
    _ax1.set_title("mAP per Skenario & Model")
    _ax1.legend()
    _ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig1.savefig(str(RESULTS_DIR / "mAP_comparison.png"), dpi=150, bbox_inches="tight")

    # 2. mAP vs mAP+RF
    fig2, _ax2 = plt.subplots(figsize=(10, 6))
    _bar_labels = [f"{_r['Scenario']}\n{_r['Model']}" for _, _r in results_df.iterrows()]
    _x2 = np.arange(len(_bar_labels))
    _ax2.bar(_x2 - 0.2, results_df["mAP_mean"].values * 100, 0.4, label="mAP", color="steelblue")
    _ax2.bar(_x2 + 0.2, results_df["mAP+RF_mean"].values * 100, 0.4, label="mAP+RF", color="coral")
    _ax2.set_xticks(_x2)
    _ax2.set_xticklabels(_bar_labels, rotation=45, ha="right", fontsize=8)
    _ax2.set_ylabel("mAP (%)")
    _ax2.set_title("mAP vs mAP + Rocchio RF")
    _ax2.legend()
    _ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig2.savefig(str(RESULTS_DIR / "mAP_vs_RF.png"), dpi=150, bbox_inches="tight")

    # 3. Heatmap
    fig3, _ax3 = plt.subplots(figsize=(12, 6))
    _m_cols = ["P@5_mean", "P@10_mean", "P@20_mean", "R@10_mean", "F1@10_mean", "mAP_mean", "mAP+RF_mean"]
    _hdata = results_df[_m_cols].values * 100
    _ylabels = [f"{_r['Scenario']} / {_r['Model']}" for _, _r in results_df.iterrows()]
    sns.heatmap(_hdata, annot=True, fmt=".1f", cmap="YlOrRd",
                xticklabels=["P@5", "P@10", "P@20", "R@10", "F1@10", "mAP", "mAP+RF"],
                yticklabels=_ylabels, ax=_ax3)
    _ax3.set_title("Heatmap Metrik Retrieval (%)")
    plt.tight_layout()
    fig3.savefig(str(RESULTS_DIR / "metrics_heatmap.png"), dpi=150, bbox_inches="tight")

    print("Visualizations saved.")
    mo.vstack([fig1, fig2, fig3])
    return


@app.cell
def _(RESULTS_DIR, best_cfg, mo, results_df):
    results_df.to_csv(str(RESULTS_DIR / "full_results.csv"), index=False)
    print(f"\n{'='*50}")
    print(f"SELESAI! Best: {best_cfg['scenario']} + {best_cfg['model']}")
    print(f"mAP: {best_cfg['mAP']*100:.2f}%")
    print(f"Results: {RESULTS_DIR.resolve()}")
    print(f"{'='*50}")

    mo.md(r"""
    ## ✅ Pipeline Selesai!

    Semua hasil tersimpan di `CBMIR_Results/`:
    - `table3_results.csv` — perbandingan 9 konfigurasi
    - `table4_per_class.csv` — per-kelas model terbaik
    - `table5_sota.csv` — perbandingan SOTA
    - `full_results.csv` — data lengkap
    - `*.png` — visualisasi
    """)
    return


if __name__ == "__main__":
    app.run()
