"""
Optional Standalone Training Script — CBMIR Tumor Otak (CE-MRI).

Pipeline identik dengan CBMIR_Tumor_Otak.ipynb (3 skenario x 3 model x 5 fold = 45 model).
Untuk publikasi di Code Ocean, training disarankan dijalankan di Google Colab H100
lalu hasil 45 file .pth (saved_models/) diunggah ke /data/ untuk dijalankan oleh test.py.
"""
import argparse
import gc
import math
import random
import tempfile
import warnings
import zipfile
from pathlib import Path

import cv2
import h5py
import imagehash
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torch.optim as optim
import torchvision.models as models
from PIL import Image as PILImage
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

warnings.filterwarnings("ignore")

SEED = 42
IMG_SIZE = 224
NUM_CLASSES = 3
DROPOUT = 0.5
VAL_FRAC = 0.15
NUM_EPOCHS = 50
LR = 1e-4
PATIENCE = 7
CLASS_LIST = ["Meningioma", "Glioma", "Pituitary"]

SCENARIOS = {
    "Original": {"scenario": "original", "aug": False},
    "Augmentation": {"scenario": "original", "aug": True},
    "Preprocess+Aug": {"scenario": "preprocessed", "aug": True},
}
SCENARIO_SLUG = {
    "Original": "Skenario1_Original",
    "Augmentation": "Skenario2_Augmentation",
    "Preprocess+Aug": "Skenario3_PreprocessAug",
}


class EfficientNetB0(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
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


def resolve_mat_files(data_dir: Path):
    mats = sorted(data_dir.rglob("*.mat"))
    if len(mats) >= 3000:
        return mats
    tmp_extract = Path(tempfile.gettempdir()) / "cbmir_train_data"
    tmp_extract.mkdir(parents=True, exist_ok=True)
    for zpath in sorted(data_dir.rglob("*.zip")):
        try:
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(tmp_extract)
        except zipfile.BadZipFile:
            pass
    for sz in sorted(tmp_extract.rglob("*.zip")):
        try:
            with zipfile.ZipFile(sz, "r") as zf2:
                zf2.extractall(tmp_extract)
        except zipfile.BadZipFile:
            pass
    return sorted(tmp_extract.rglob("*.mat"))


def preprocess_s3(image):
    img = image.copy().astype(np.float64)
    p1, p99 = np.percentile(img, [1, 99])
    img = np.clip(img, p1, p99)
    img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is not None and len(coords) > 100:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 5
        img = img[max(0, y - pad):min(img.shape[0], y + h + pad), max(0, x - pad):min(img.shape[1], x + w + pad)]
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)


def minmax_u8(image):
    f = image.astype(np.float64)
    return ((f - f.min()) / (f.max() - f.min() + 1e-8) * 255).astype(np.uint8)


def resize_u8(u8):
    interp = cv2.INTER_AREA if max(u8.shape) > IMG_SIZE else cv2.INTER_LINEAR
    return cv2.resize(u8, (IMG_SIZE, IMG_SIZE), interpolation=interp)


def set_train_mode(model):
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def prepare_batch(xb_u8, augment, device, mean_t, std_t):
    x = xb_u8.float().div_(255.0).unsqueeze(1)
    if augment:
        bsize = x.size(0)
        ang = (torch.rand(bsize, device=device) * 2 - 1) * (15 * math.pi / 180)
        sc = 0.9 + 0.2 * torch.rand(bsize, device=device)
        flip = 1.0 - 2.0 * (torch.rand(bsize, device=device) < 0.5).float()
        cos, sin = torch.cos(ang), torch.sin(ang)
        theta = torch.zeros(bsize, 2, 3, device=device)
        theta[:, 0, 0] = cos * flip / sc
        theta[:, 0, 1] = -sin / sc
        theta[:, 1, 0] = sin * flip / sc
        theta[:, 1, 1] = cos / sc
        grid = Fn.affine_grid(theta, list(x.shape), align_corners=False)
        x = Fn.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        b = 0.8 + 0.4 * torch.rand(bsize, 1, 1, 1, device=device)
        x = (x * b).clamp_(0, 1)
        c = 0.8 + 0.4 * torch.rand(bsize, 1, 1, 1, device=device)
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * c + m).clamp_(0, 1)
    x = (x.expand(-1, 3, -1, -1) - mean_t) / std_t
    return x.contiguous(memory_format=torch.channels_last) if device.type == "cuda" else x


def iterate_batches(x_t, y_t, idx, batch_size, shuffle, augment, device, mean_t, std_t):
    idx_t = torch.as_tensor(idx, device=device, dtype=torch.long)
    if shuffle:
        idx_t = idx_t[torch.randperm(len(idx_t), device=device)]
    for s in range(0, len(idx_t), batch_size):
        b = idx_t[s:s + batch_size]
        if shuffle and len(b) < 2:
            continue
        yield prepare_batch(x_t[b], augment, device, mean_t, std_t), y_t[b]


def train_one_fold(model, x_t, y_t, sub_idx, val_idx, augment, device, batch_size, eval_bs, use_amp, amp_dtype):
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = (
        torch.amp.GradScaler(device.type, enabled=use_scaler)
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_scaler)
    )

    best_loss, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(NUM_EPOCHS):
        set_train_mode(model)
        tl, tc, tn = 0.0, 0, 0
        for imgs, labels in iterate_batches(x_t, y_t, sub_idx, batch_size, True, augment, device, mean_t, std_t):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out, _ = model(imgs)
            loss = criterion(out.float(), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tl += loss.item() * len(labels)
            tc += (out.argmax(1) == labels).sum().item()
            tn += len(labels)

        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in iterate_batches(x_t, y_t, val_idx, eval_bs, False, False, device, mean_t, std_t):
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    out, _ = model(imgs)
                vl += criterion(out.float(), labels).item() * len(labels)
                vc += (out.argmax(1) == labels).sum().item()
                vn += len(labels)

        hist.append({"epoch": ep + 1, "train_loss": tl / tn, "train_acc": tc / tn, "val_loss": vl / vn, "val_acc": vc / vn})
        scheduler.step(vl / vn)
        if vl / vn < best_loss:
            best_loss, bad = vl / vn, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model, hist


def main():
    parser = argparse.ArgumentParser(description="Optional Standalone Training — CBMIR Tumor Otak")
    default_data = Path("/data") if Path("/data").exists() else Path("../../brain_tumor_data")
    default_out = Path("/results/saved_models") if Path("/results").exists() else Path("../data/saved_models")
    parser.add_argument("--data-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=default_out)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        batch_size = 128 if vram_gb >= 20 else 64
        eval_bs = 256 if vram_gb >= 20 else 128
    else:
        batch_size, eval_bs = 32, 64

    records, raw_images = [], []
    for fp in resolve_mat_files(args.data_dir):
        try:
            with h5py.File(fp, "r") as f:
                if "cjdata" not in f:
                    continue
                cj = f["cjdata"]
                records.append({"label": int(cj["label"][0, 0]), "pid": "".join(chr(int(c)) for c in cj["PID"][:].flatten()).strip()})
                raw_images.append(np.array(cj["image"][:]).T)
        except Exception:
            pass

    df = pd.DataFrame(records)
    df["phash"] = [str(imagehash.phash(PILImage.fromarray(minmax_u8(im)), hash_size=16)) for im in raw_images]
    df["src_idx"] = np.arange(len(df))
    seen, remove = {}, []
    for i, r in df.iterrows():
        if r["phash"] in seen and r["pid"] != seen[r["phash"]]:
            remove.append(i)
        else:
            seen.setdefault(r["phash"], r["pid"])
    clean_df = df.drop(remove).reset_index(drop=True) if remove else df.reset_index(drop=True)

    labels_np = clean_df["label"].values
    pids = clean_df["pid"].values
    fold_splits = list(GroupKFold(n_splits=5).split(np.arange(len(clean_df)), labels_np, pids))

    orig_np = np.stack([resize_u8(minmax_u8(raw_images[s])) for s in clean_df["src_idx"].values])
    prep_np = np.stack([resize_u8(preprocess_s3(raw_images[s])) for s in clean_df["src_idx"].values])
    tensors = {"original": torch.from_numpy(orig_np).to(device), "preprocessed": torch.from_numpy(prep_np).to(device)}
    y_t = torch.from_numpy((labels_np - 1).astype(np.int64)).to(device)
    del raw_images, orig_np, prep_np
    gc.collect()

    for sc_name, sc_cfg in SCENARIOS.items():
        x_t = tensors[sc_cfg["scenario"]]
        for m_name, m_cls in MODEL_REGISTRY.items():
            for fi, (tr_idx, _) in enumerate(fold_splits):
                torch.manual_seed(SEED + fi)
                np.random.seed(SEED + fi)
                sub_pos, val_pos = next(GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED + fi).split(np.arange(len(tr_idx)), groups=pids[tr_idx]))
                model, hist = train_one_fold(m_cls(), x_t, y_t, tr_idx[sub_pos], tr_idx[val_pos], sc_cfg["aug"], device, batch_size, eval_bs, use_amp, amp_dtype)
                state_fp16 = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
                out_p = args.output_dir / f"Model_{SCENARIO_SLUG[sc_name]}_{m_name}_fold{fi + 1}.pth"
                torch.save({"state_dict": state_fp16, "scenario": sc_name, "model": m_name, "fold": fi + 1, "class_list": CLASS_LIST, "img_size": IMG_SIZE, "history": hist}, out_p)
                print(f"Saved {out_p.name}", flush=True)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
