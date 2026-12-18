"""Read-only CBMIR inference, retrieval, Rocchio RF, and analytics engine.

Reads existing assets strictly read-only from:
- codeocean_capsule/data/saved_models/*.pth
- codeocean_capsule/data/class_labels.json
- codeocean_capsule/data/fold_splits.json
- brain_tumor_data/*.mat
- results/* and results/error_analysis/*
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image as PILImage
from torchvision import models

IMG_SIZE = 224
NUM_CLASSES = 3
DROPOUT = 0.3

SCENARIOS = ["Original", "Augmentation", "Preprocess+Aug"]
MODEL_NAMES = ["ResNet50", "EfficientNet-B0", "DenseNet121"]
FOLDS = [1, 2, 3, 4, 5]

SCENARIO_SLUG = {
    "Original": "Skenario1_Original",
    "Augmentation": "Skenario2_Augmentation",
    "Preprocess+Aug": "Skenario3_PreprocessAug",
}
EMBED_DIMS = {"EfficientNet-B0": 1280, "ResNet50": 2048, "DenseNet121": 1024}

DEFAULT_CONFIG = {
    "scenario": "Augmentation",
    "model": "ResNet50",
    "fold": 1,
    "top_k": 10,
    "alpha": 1.0,
    "beta": 1.0,
    "gamma": 0.25,
}

CHART_DEFINITIONS = [
    {
        "id": "mAP_comparison",
        "title": "Perbandingan mAP 9 Kombinasi Eksperimen",
        "category": "Hasil Utama",
        "description": "Perbandingan mean Average Precision (mAP) seluruh 3 skenario x 3 arsitektur CNN pada 5-fold patient-level CV.",
        "rel_path": "mAP_comparison.png",
    },
    {
        "id": "mAP_vs_RF",
        "title": "Peningkatan mAP Sebelum vs Sesudah Rocchio RF",
        "category": "Rocchio RF",
        "description": "Dampak iterasi Rocchio Relevance Feedback terhadap mAP pada seluruh skenario dan arsitektur.",
        "rel_path": "mAP_vs_RF.png",
    },
    {
        "id": "metrics_heatmap",
        "title": "Heatmap Metrik Retrieval Lengkap (P@5, P@10, mAP, mAP+RF)",
        "category": "Hasil Utama",
        "description": "Matriks ringkas performa seluruh konfigurasi pada eksperimen Google Colab H100.",
        "rel_path": "metrics_heatmap.png",
    },
    {
        "id": "fig_confusion",
        "title": "Confusion Matrix Top-10 Retrieval & Klasifikasi",
        "category": "Error Analysis",
        "description": "Analisis kekeliruan antar kelas tumor pada konfigurasi terbaik (Augmentation + ResNet50).",
        "rel_path": "error_analysis/fig_confusion.png",
    },
    {
        "id": "fig_tsne",
        "title": "Visualisasi t-SNE Feature Embedding (2048-D)",
        "category": "Error Analysis",
        "description": "Proyeksi 2D sebaran vektor fitur ResNet50 (Augmentation) untuk Meningioma, Glioma, dan Pituitary.",
        "rel_path": "error_analysis/fig_tsne.png",
    },
    {
        "id": "fig_ap_distribution",
        "title": "Distribusi Average Precision per Kelas Tumor",
        "category": "Error Analysis",
        "description": "Sebaran skor AP tiap query pada Meningioma, Glioma, dan Pituitary.",
        "rel_path": "error_analysis/fig_ap_distribution.png",
    },
    {
        "id": "fig_ap_vs_tumor_size",
        "title": "Korelasi Ukuran Tumor (%) vs Skor AP Retrieval",
        "category": "Error Analysis",
        "description": "Perbandingan performa retrieval pada kuartil ukuran tumor Kecil, Sedang, dan Besar.",
        "rel_path": "error_analysis/fig_ap_vs_tumor_size.png",
    },
    {
        "id": "fig_training_curves",
        "title": "Kurva Pelatihan & Validasi 5-Fold CV",
        "category": "Pelatihan",
        "description": "Dinamika loss dan akurasi selama proses fine-tuning pada Google Colab H100.",
        "rel_path": "error_analysis/fig_training_curves.png",
    },
    {
        "id": "fig_retrieval_examples",
        "title": "Contoh Kualitatif Retrieval Berhasil vs Sulit",
        "category": "Error Analysis",
        "description": "Studi kasus query dengan AP tinggi dan query ambigu pada dataset Figshare CE-MRI.",
        "rel_path": "error_analysis/fig_retrieval_examples.png",
    },
    {
        "id": "sample_images",
        "title": "Sampel Representatif Tiga Kelas Tumor CE-MRI",
        "category": "Dataset",
        "description": "Ilustrasi citra T1-weighted CE-MRI Meningioma, Glioma, dan Pituitary dari dataset Figshare.",
        "rel_path": "sample_images.png",
    },
]


class EfficientNetB0(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed_dim = 1280
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(1280, NUM_CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.pool(self.features(x)).flatten(1)
        return self.classifier(feat), feat


class ResNet50Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = models.resnet50(weights=None)
        self.embed_dim = 2048
        self.backbone = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
        )
        self.layer4 = base.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(2048, NUM_CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.pool(self.layer4(self.backbone(x))).flatten(1)
        return self.classifier(feat), feat


class DenseNet121Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        base = models.densenet121(weights=None)
        self.embed_dim = 1024
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(1024, NUM_CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.pool(Fn.relu(self.features(x), inplace=False)).flatten(1)
        return self.classifier(feat), feat


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "EfficientNet-B0": EfficientNetB0,
    "ResNet50": ResNet50Model,
    "DenseNet121": DenseNet121Model,
}


def minmax_u8(image: np.ndarray) -> np.ndarray:
    f = image.astype(np.float64)
    return ((f - f.min()) / (f.max() - f.min() + 1e-8) * 255.0).astype(np.uint8)


def preprocess_s3(image: np.ndarray) -> np.ndarray:
    """Scenario 3 preprocessing: percentile [1, 99] clip, min-max, Otsu crop, CLAHE."""
    img = image.copy().astype(np.float64)
    p1, p99 = np.percentile(img, [1, 99])
    img = np.clip(img, p1, p99)
    img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255.0).astype(np.uint8)
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is not None and len(coords) > 100:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 5
        img = img[
            max(0, y - pad) : min(img.shape[0], y + h + pad),
            max(0, x - pad) : min(img.shape[1], x + w + pad),
        ]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def resize_u8(u8: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    interp = cv2.INTER_AREA if max(u8.shape) > size else cv2.INTER_LINEAR
    return cv2.resize(u8, (size, size), interpolation=interp)


def _format_gallery_input(raw_img: np.ndarray, scenario: str) -> np.ndarray:
    if scenario == "Preprocess+Aug":
        return resize_u8(preprocess_s3(raw_img), IMG_SIZE)
    return resize_u8(minmax_u8(raw_img), IMG_SIZE)


class CBMIREngine:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root.resolve()
        self.data_dir = Path(os.environ.get("NEURORETRIEVE_DATA_DIR") or (self.project_root / "brain_tumor_data"))
        self.models_dir = Path(
            os.environ.get("NEURORETRIEVE_MODELS_DIR")
            or (self.project_root / "codeocean_capsule" / "data" / "saved_models")
        )
        self.labels_path = Path(
            os.environ.get("NEURORETRIEVE_LABELS_PATH")
            or (self.project_root / "codeocean_capsule" / "data" / "class_labels.json")
        )
        self.splits_path = Path(
            os.environ.get("NEURORETRIEVE_SPLITS_PATH")
            or (self.project_root / "codeocean_capsule" / "data" / "fold_splits.json")
        )
        self.results_dir = Path(os.environ.get("NEURORETRIEVE_RESULTS_DIR") or (self.project_root / "results"))
        self.cache_dir = Path(
            os.environ.get("NEURORETRIEVE_CACHE_DIR") or (self.project_root / "dashboard" / ".cache")
        )
        self.thumbs_dir = self.cache_dir / "thumbs"
        self.full_dir = self.cache_dir / "full"
        self.embs_dir = self.cache_dir / "embs"
        for d in [self.cache_dir, self.thumbs_dir, self.full_dir, self.embs_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            self.device_name = torch.cuda.get_device_name(0)
        else:
            self.device_name = "CPU"

        self.class_names: dict[int, str] = self._load_class_labels()
        self.fold_test_pids: dict[int, set[str]] = self._load_fold_splits()
        self.model_count: int = len(list(self.models_dir.glob("Model_*.pth")))

        self.dataset_records: list[dict[str, Any]] = []
        self.pid_to_test_fold: dict[str, int] = {}
        for f, pids in self.fold_test_pids.items():
            for p in pids:
                self.pid_to_test_fold[p] = f

        self._lock = threading.RLock()
        self._model_cache: OrderedDict[tuple[str, str, int], nn.Module] = OrderedDict()
        self._gallery_cache: OrderedDict[tuple[str, str, int], dict[str, Any]] = OrderedDict()
        self._query_sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._samples_cache: dict[int, list[dict[str, Any]]] = {}
        self._analytics_cache: dict[str, Any] | None = None

        self.prewarm_done = False
        self.prewarm_error: str | None = None

        self._build_or_load_dataset_index()
        self._analytics_cache = self._load_analytics()

    def _load_class_labels(self) -> dict[int, str]:
        if self.labels_path.exists():
            raw = json.loads(self.labels_path.read_text(encoding="utf-8"))
            return {int(k): str(v) for k, v in raw.items()}
        return {1: "Meningioma", 2: "Glioma", 3: "Pituitary"}

    def _load_fold_splits(self) -> dict[int, set[str]]:
        spec = json.loads(self.splits_path.read_text(encoding="utf-8"))
        return {int(f["fold"]): set(f["test_pids"]) for f in spec["folds"]}

    def _build_or_load_dataset_index(self) -> None:
        index_path = self.cache_dir / "dataset_index.json"
        if index_path.exists():
            data = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) >= 3000:
                if not Path(data[0]["path"]).exists():
                    for rec in data:
                        rec["path"] = str(self.data_dir / rec["filename"])
                self.dataset_records = data
                return

        mat_files = sorted(self.data_dir.glob("*.mat"), key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name))
        records: list[dict[str, Any]] = []
        idx = 0
        for fp in mat_files:
            try:
                with h5py.File(fp, "r") as f:
                    if "cjdata" not in f:
                        continue
                    cj = f["cjdata"]
                    label = int(cj["label"][0, 0])
                    pid = "".join(chr(int(c)) for c in cj["PID"][:].flatten()).strip()
                    mask = np.array(cj["tumorMask"][:]).T.astype(bool)
                    area_pct = float(mask.sum() / mask.size * 100.0)
                    records.append(
                        {
                            "idx": idx,
                            "filename": fp.name,
                            "path": str(fp),
                            "label": label,
                            "class_name": self.class_names.get(label, f"Class {label}"),
                            "pid": pid,
                            "tumor_area_pct": round(area_pct, 3),
                            "test_fold": int(self.pid_to_test_fold.get(pid, 1)),
                        }
                    )
                    idx += 1
            except Exception:
                continue

        index_path.write_text(json.dumps(records), encoding="utf-8")
        self.dataset_records = records

    def start_background_prewarm(self) -> None:
        def _worker() -> None:
            try:
                self._ensure_gallery_loaded(
                    DEFAULT_CONFIG["scenario"],
                    DEFAULT_CONFIG["model"],
                    DEFAULT_CONFIG["fold"],
                )
                # Ensure quick thumbnails for fold 1 samples are pre-rendered
                for s in self.get_samples(DEFAULT_CONFIG["fold"]):
                    self.ensure_thumbnail_webp(s["idx"])
                self.prewarm_done = True
            except Exception as exc:
                self.prewarm_error = str(exc)

        t = threading.Thread(target=_worker, name="cbmir-prewarm", daemon=True)
        t.start()

    def _read_raw_mat_image(self, idx: int) -> np.ndarray:
        rec = self.dataset_records[idx]
        with h5py.File(rec["path"], "r") as f:
            return np.array(f["cjdata"]["image"][:]).T

    def ensure_thumbnail_webp(self, idx: int) -> Path:
        if idx < 0 or idx >= len(self.dataset_records):
            raise IndexError(f"Sample index {idx} out of range")
        out = self.thumbs_dir / f"{idx}.webp"
        if out.exists():
            return out
        raw = self._read_raw_mat_image(idx)
        u8 = resize_u8(minmax_u8(raw), 192)
        img = PILImage.fromarray(u8, mode="L")
        tmp = out.with_suffix(".webp.tmp")
        img.save(tmp, format="WEBP", quality=82, method=4)
        os.replace(tmp, out)
        return out

    def ensure_full_png(self, idx: int) -> Path:
        if idx < 0 or idx >= len(self.dataset_records):
            raise IndexError(f"Sample index {idx} out of range")
        out = self.full_dir / f"{idx}.png"
        if out.exists():
            return out
        raw = self._read_raw_mat_image(idx)
        u8 = resize_u8(minmax_u8(raw), 512)
        img = PILImage.fromarray(u8, mode="L")
        tmp = out.with_suffix(".png.tmp")
        img.save(tmp, format="PNG", optimize=True)
        os.replace(tmp, out)
        return out

    def _ckpt_path(self, scenario: str, model_name: str, fold: int) -> Path:
        slug = SCENARIO_SLUG[scenario]
        return self.models_dir / f"Model_{slug}_{model_name}_fold{fold}.pth"

    def _get_model(self, scenario: str, model_name: str, fold: int) -> nn.Module:
        key = (scenario, model_name, fold)
        with self._lock:
            if key in self._model_cache:
                self._model_cache.move_to_end(key)
                return self._model_cache[key]

        ckpt_path = self._ckpt_path(scenario, model_name, fold)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path.name}")

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        state_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
        model = MODEL_REGISTRY[model_name]()
        model.load_state_dict(state_fp32)
        model = model.to(self.device)
        model.eval()

        with self._lock:
            self._model_cache[key] = model
            self._model_cache.move_to_end(key)
            while len(self._model_cache) > 6:
                self._model_cache.popitem(last=False)
        return model

    @torch.no_grad()
    def _infer_single(self, model: nn.Module, raw_img: np.ndarray, scenario: str) -> tuple[torch.Tensor, list[dict[str, Any]], str, float]:
        u8 = _format_gallery_input(raw_img, scenario)
        arr = torch.from_numpy(u8).to(self.device).float().div_(255.0).unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
        mean_t = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std_t = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        xb = (arr - mean_t) / std_t
        logits, emb = model(xb)
        emb_norm = Fn.normalize(emb.float(), p=2, dim=1).squeeze(0).cpu()
        probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().tolist()

        prob_list: list[dict[str, Any]] = []
        best_i = int(np.argmax(probs))
        for i, p in enumerate(probs):
            lbl_num = i + 1
            prob_list.append(
                {
                    "label": lbl_num,
                    "class_name": self.class_names[lbl_num],
                    "probability": round(float(p), 6),
                }
            )
        return emb_norm, prob_list, self.class_names[best_i + 1], float(probs[best_i])

    @torch.no_grad()
    def _ensure_gallery_loaded(self, scenario: str, model_name: str, fold: int) -> dict[str, Any]:
        key = (scenario, model_name, fold)
        with self._lock:
            if key in self._gallery_cache:
                self._gallery_cache.move_to_end(key)
                return self._gallery_cache[key]

        slug = SCENARIO_SLUG[scenario]
        cache_pt = self.embs_dir / f"{slug}_{model_name}_fold{fold}.pt"

        if cache_pt.exists():
            payload = torch.load(cache_pt, map_location="cpu", weights_only=False)
            embs_fp32 = payload["gallery_embs"].float()
            gallery_indices = list(payload["gallery_indices"])
        else:
            test_pids = self.fold_test_pids[fold]
            gallery_indices = [r["idx"] for r in self.dataset_records if r["pid"] not in test_pids]

            model = self._get_model(scenario, model_name, fold)
            mean_t = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std_t = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

            batch_size = 64 if self.device.type == "cuda" else 32
            embs_chunks: list[torch.Tensor] = []
            for s in range(0, len(gallery_indices), batch_size):
                chunk_ids = gallery_indices[s : s + batch_size]
                imgs = [_format_gallery_input(self._read_raw_mat_image(i), scenario) for i in chunk_ids]
                batch_u8 = torch.from_numpy(np.stack(imgs)).to(self.device)
                xb = batch_u8.float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
                xb = (xb - mean_t) / std_t
                _, emb = model(xb)
                embs_chunks.append(Fn.normalize(emb.float(), p=2, dim=1).cpu())

            embs_fp32 = torch.cat(embs_chunks, dim=0)
            tmp_pt = cache_pt.with_suffix(".pt.tmp")
            torch.save(
                {
                    "gallery_embs": embs_fp32.half(),
                    "gallery_indices": gallery_indices,
                },
                tmp_pt,
            )
            os.replace(tmp_pt, cache_pt)

        pos_map = {g_idx: pos for pos, g_idx in enumerate(gallery_indices)}
        entry = {
            "gallery_embs": embs_fp32,
            "gallery_indices": gallery_indices,
            "pos_map": pos_map,
        }
        with self._lock:
            self._gallery_cache[key] = entry
            self._gallery_cache.move_to_end(key)
            while len(self._gallery_cache) > 6:
                self._gallery_cache.popitem(last=False)
        return entry

    def get_samples(self, fold: int) -> list[dict[str, Any]]:
        if fold not in FOLDS:
            raise ValueError(f"Fold harus antara 1 dan 5, diterima: {fold}")
        if fold in self._samples_cache:
            return self._samples_cache[fold]

        test_recs = [r for r in self.dataset_records if r["test_fold"] == fold]
        selected: list[dict[str, Any]] = []
        # Pick 2 deterministic representative slices per class (moderate tumor area)
        for lbl in [1, 2, 3]:
            cls_recs = sorted(
                [r for r in test_recs if r["label"] == lbl],
                key=lambda x: (-x["tumor_area_pct"], x["idx"]),
            )
            if len(cls_recs) >= 4:
                picks = [cls_recs[len(cls_recs) // 6], cls_recs[len(cls_recs) // 2]]
            else:
                picks = cls_recs[:2]
            for r in picks:
                selected.append(
                    {
                        "idx": r["idx"],
                        "filename": r["filename"],
                        "pid": r["pid"],
                        "label": r["label"],
                        "class_name": r["class_name"],
                        "tumor_area_pct": r["tumor_area_pct"],
                        "fold": fold,
                        "thumbnail_url": f"/api/thumbnails/{r['idx']}.webp",
                        "full_url": f"/api/images/{r['idx']}.png",
                    }
                )
        self._samples_cache[fold] = selected
        return selected

    def _validate_params(self, scenario: str, model_name: str, fold: int, top_k: int) -> int:
        if scenario not in SCENARIO_SLUG:
            raise ValueError(f"Skenario tidak valid: {scenario}")
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Arsitektur model tidak valid: {model_name}")
        if fold not in FOLDS:
            raise ValueError(f"Fold tidak valid: {fold}")
        return max(1, min(20, int(top_k)))

    def _rank_and_format(
        self,
        q_emb: torch.Tensor,
        gallery: dict[str, Any],
        top_k: int,
        query_label: int | None,
        prev_ranks: dict[int, int] | None = None,
        prev_sims: dict[int, float] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sims = torch.mv(gallery["gallery_embs"], q_emb)
        vals, top_pos = torch.topk(sims, k=min(top_k, len(gallery["gallery_indices"])))

        results: list[dict[str, Any]] = []
        class_counts: dict[str, int] = {name: 0 for name in self.class_names.values()}
        matches = 0
        for rank_i, (pos_t, sim_t) in enumerate(zip(top_pos.tolist(), vals.tolist()), start=1):
            g_idx = gallery["gallery_indices"][pos_t]
            rec = self.dataset_records[g_idx]
            cname = rec["class_name"]
            class_counts[cname] = class_counts.get(cname, 0) + 1
            is_match = (rec["label"] == query_label) if query_label is not None else None
            if is_match:
                matches += 1

            prev_r = prev_ranks.get(g_idx) if prev_ranks else None
            prev_s = prev_sims.get(g_idx) if prev_sims else None
            rank_delta = (prev_r - rank_i) if prev_r is not None else None
            sim_delta = (float(sim_t) - prev_s) if prev_s is not None else None

            results.append(
                {
                    "rank": rank_i,
                    "gallery_idx": g_idx,
                    "filename": rec["filename"],
                    "similarity": round(float(sim_t), 4),
                    "label": rec["label"],
                    "class_name": cname,
                    "pid": rec["pid"],
                    "tumor_area_pct": rec["tumor_area_pct"],
                    "thumbnail_url": f"/api/thumbnails/{g_idx}.webp",
                    "full_url": f"/api/images/{g_idx}.png",
                    "is_match": is_match,
                    "previous_rank": prev_r,
                    "rank_delta": rank_delta,
                    "similarity_delta": round(sim_delta, 4) if sim_delta is not None else None,
                }
            )

        top_class = max(class_counts.items(), key=lambda kv: kv[1])[0]
        consensus = {
            "top_class": top_class,
            "count": class_counts[top_class],
            "total": len(results),
            "class_counts": class_counts,
            "precision_at_k": round(matches / len(results), 4) if (query_label is not None and results) else None,
        }
        return results, consensus

    def _save_query_session(
        self,
        q_emb: torch.Tensor,
        scenario: str,
        model_name: str,
        fold: int,
        query_label: int | None,
        gallery: dict[str, Any],
        initial_p_at_k: float | None,
    ) -> str:
        query_id = uuid.uuid4().hex
        sims = torch.mv(gallery["gallery_embs"], q_emb)
        order = torch.argsort(sims, descending=True).tolist()
        rank_map = {gallery["gallery_indices"][pos]: rank for rank, pos in enumerate(order, start=1)}
        sim_map = {gallery["gallery_indices"][pos]: float(sims[pos].item()) for pos in order}

        with self._lock:
            self._query_sessions[query_id] = {
                "q_emb": q_emb,
                "scenario": scenario,
                "model": model_name,
                "fold": fold,
                "query_label": query_label,
                "initial_ranks": rank_map,
                "initial_sims": sim_map,
                "initial_p_at_k": initial_p_at_k,
            }
            self._query_sessions.move_to_end(query_id)
            while len(self._query_sessions) > 64:
                self._query_sessions.popitem(last=False)
        return query_id

    def search_sample(self, sample_idx: int, scenario: str, model_name: str, fold: int, top_k: int) -> dict[str, Any]:
        top_k = self._validate_params(scenario, model_name, fold, top_k)
        if sample_idx < 0 or sample_idx >= len(self.dataset_records):
            raise IndexError(f"Sample index {sample_idx} tidak ditemukan.")

        t0 = time.perf_counter()
        rec = self.dataset_records[sample_idx]
        raw_img = self._read_raw_mat_image(sample_idx)
        model = self._get_model(scenario, model_name, fold)
        gallery = self._ensure_gallery_loaded(scenario, model_name, fold)

        q_emb, probs, pred_class, confidence = self._infer_single(model, raw_img, scenario)
        results, consensus = self._rank_and_format(q_emb, gallery, top_k, rec["label"])
        query_id = self._save_query_session(
            q_emb=q_emb,
            scenario=scenario,
            model_name=model_name,
            fold=fold,
            query_label=rec["label"],
            gallery=gallery,
            initial_p_at_k=consensus["precision_at_k"],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "query_id": query_id,
            "latency_ms": latency_ms,
            "scenario": scenario,
            "model": model_name,
            "embed_dim": EMBED_DIMS[model_name],
            "fold": fold,
            "top_k": top_k,
            "gallery_size": len(gallery["gallery_indices"]),
            "query_info": {
                "source": "sample",
                "idx": rec["idx"],
                "filename": rec["filename"],
                "pid": rec["pid"],
                "label": rec["label"],
                "class_name": rec["class_name"],
                "tumor_area_pct": rec["tumor_area_pct"],
                "preview_url": f"/api/images/{rec['idx']}.png",
                "is_test_split": rec["test_fold"] == fold,
            },
            "classification": {
                "predicted_class": pred_class,
                "confidence": round(confidence, 6),
                "probabilities": probs,
            },
            "consensus": consensus,
            "results": results,
        }

    def search_upload(self, filename: str, file_bytes: bytes, scenario: str, model_name: str, fold: int, top_k: int) -> dict[str, Any]:
        top_k = self._validate_params(scenario, model_name, fold, top_k)
        ext = Path(filename or "upload.png").suffix.lower()

        gt_label: int | None = None
        pid: str | None = None
        area_pct: float | None = None

        if ext == ".mat":
            with h5py.File(BytesIO(file_bytes), "r") as f:
                if "cjdata" not in f:
                    raise ValueError("File .mat tidak memiliki grup 'cjdata' yang valid.")
                cj = f["cjdata"]
                raw_img = np.array(cj["image"][:]).T
                if "label" in cj:
                    gt_label = int(cj["label"][0, 0])
                if "PID" in cj:
                    pid = "".join(chr(int(c)) for c in cj["PID"][:].flatten()).strip()
                if "tumorMask" in cj:
                    mask = np.array(cj["tumorMask"][:]).T.astype(bool)
                    area_pct = round(float(mask.sum() / mask.size * 100.0), 3)
        else:
            img = PILImage.open(BytesIO(file_bytes)).convert("L")
            raw_img = np.array(img)

        t0 = time.perf_counter()
        model = self._get_model(scenario, model_name, fold)
        gallery = self._ensure_gallery_loaded(scenario, model_name, fold)
        q_emb, probs, pred_class, confidence = self._infer_single(model, raw_img, scenario)
        results, consensus = self._rank_and_format(q_emb, gallery, top_k, gt_label)

        query_id = self._save_query_session(
            q_emb=q_emb,
            scenario=scenario,
            model_name=model_name,
            fold=fold,
            query_label=gt_label,
            gallery=gallery,
            initial_p_at_k=consensus["precision_at_k"],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        import base64

        preview_u8 = resize_u8(minmax_u8(raw_img), 384)
        buf = BytesIO()
        PILImage.fromarray(preview_u8, mode="L").save(buf, format="PNG", optimize=True)
        preview_b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        return {
            "query_id": query_id,
            "latency_ms": latency_ms,
            "scenario": scenario,
            "model": model_name,
            "embed_dim": EMBED_DIMS[model_name],
            "fold": fold,
            "top_k": top_k,
            "gallery_size": len(gallery["gallery_indices"]),
            "query_info": {
                "source": "upload",
                "idx": None,
                "filename": filename or "uploaded_mri",
                "pid": pid,
                "label": gt_label,
                "class_name": self.class_names.get(gt_label) if gt_label else None,
                "tumor_area_pct": area_pct,
                "preview_url": preview_b64,
                "is_test_split": None,
            },
            "classification": {
                "predicted_class": pred_class,
                "confidence": round(confidence, 6),
                "probabilities": probs,
            },
            "consensus": consensus,
            "results": results,
        }

    def rerank_rocchio(
        self,
        query_id: str,
        relevant_ids: list[int],
        non_relevant_ids: list[int],
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.25,
        top_k: int = 10,
    ) -> dict[str, Any]:
        with self._lock:
            sess = self._query_sessions.get(query_id)
        if not sess:
            raise KeyError("Sesi query tidak ditemukan atau telah kedaluwarsa. Jalankan pencarian ulang.")

        t0 = time.perf_counter()
        gallery = self._ensure_gallery_loaded(sess["scenario"], sess["model"], sess["fold"])
        pos_map = gallery["pos_map"]
        embs = gallery["gallery_embs"]

        rel_pos = [pos_map[i] for i in relevant_ids if i in pos_map]
        nonrel_pos = [pos_map[i] for i in non_relevant_ids if i in pos_map]

        q_new = float(alpha) * sess["q_emb"].clone()
        if rel_pos:
            q_new = q_new + float(beta) * embs[rel_pos].mean(dim=0)
        if nonrel_pos:
            q_new = q_new - float(gamma) * embs[nonrel_pos].mean(dim=0)
        q_new = Fn.normalize(q_new, p=2, dim=0)

        top_k = max(1, min(20, int(top_k)))
        results, consensus = self._rank_and_format(
            q_new,
            gallery,
            top_k,
            sess["query_label"],
            prev_ranks=sess["initial_ranks"],
            prev_sims=sess["initial_sims"],
        )

        init_p = sess["initial_p_at_k"]
        new_p = consensus["precision_at_k"]
        p_delta = round(new_p - init_p, 4) if (init_p is not None and new_p is not None) else None
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "query_id": query_id,
            "latency_ms": latency_ms,
            "rf_params": {"alpha": float(alpha), "beta": float(beta), "gamma": float(gamma)},
            "n_relevant": len(rel_pos),
            "n_non_relevant": len(nonrel_pos),
            "initial_precision_at_k": init_p,
            "precision_delta": p_delta,
            "consensus": consensus,
            "results": results,
        }

    def _load_analytics(self) -> dict[str, Any]:
        t3_df = pd.read_csv(self.results_dir / "table3_results.csv")
        t4_df = pd.read_csv(self.results_dir / "table4_per_class.csv")
        t5_df = pd.read_csv(self.results_dir / "table5_sota.csv")
        fold_df = pd.read_csv(self.results_dir / "error_analysis" / "fold_summary.csv")
        summary = json.loads((self.results_dir / "error_analysis" / "summary.json").read_text(encoding="utf-8"))

        # Exact chart dimensions from PNG headers
        charts: list[dict[str, Any]] = []
        for ch in CHART_DEFINITIONS:
            img_path = self.results_dir / ch["rel_path"]
            w, h = 1200, 800
            if img_path.exists():
                with PILImage.open(img_path) as im:
                    w, h = im.size
            charts.append(
                {
                    "id": ch["id"],
                    "title": ch["title"],
                    "category": ch["category"],
                    "description": ch["description"],
                    "url": f"/api/charts/{ch['id']}",
                    "width": int(w),
                    "height": int(h),
                }
            )

        # Compute summary KPIs cleanly from Table 3 (float prefix before '±')
        def _mean_val(s: str) -> float:
            return float(str(s).split("±")[0].strip())

        t3_records = t3_df.to_dict(orient="records")
        best_map_row = max(t3_records, key=lambda r: _mean_val(r["mAP"]))
        best_rf_row = max(t3_records, key=lambda r: _mean_val(r["mAP+RF"]))
        best_p10_row = max(t3_records, key=lambda r: _mean_val(r["P@10"]))

        class_counts: dict[str, int] = {}
        patient_sets: dict[str, set[str]] = {}
        for r in self.dataset_records:
            cn = r["class_name"]
            class_counts[cn] = class_counts.get(cn, 0) + 1
            patient_sets.setdefault(cn, set()).add(r["pid"])

        return {
            "kpis": {
                "best_map": _mean_val(best_map_row["mAP"]),
                "best_map_str": best_map_row["mAP"],
                "best_map_label": f"{best_map_row['Scenario']} + {best_map_row['Model']}",
                "best_map_rf": _mean_val(best_rf_row["mAP+RF"]),
                "best_map_rf_str": best_rf_row["mAP+RF"],
                "best_map_rf_label": f"{best_rf_row['Scenario']} + {best_rf_row['Model']}",
                "best_p10": _mean_val(best_p10_row["P@10"]),
                "best_p10_str": best_p10_row["P@10"],
                "best_p10_label": f"{best_p10_row['Scenario']} + {best_p10_row['Model']}",
                "cls_acc": round(float(summary["overall"]["cls_acc"]) * 100.0, 2),
                "total_slices": len(self.dataset_records),
                "total_patients": len({r["pid"] for r in self.dataset_records}),
                "total_models": self.model_count,
            },
            "table3": t3_records,
            "table4": t4_df.to_dict(orient="records"),
            "table5": t5_df.to_dict(orient="records"),
            "folds": fold_df.to_dict(orient="records"),
            "summary": summary,
            "dataset_breakdown": [
                {
                    "class_name": cname,
                    "slices": class_counts.get(cname, 0),
                    "patients": len(patient_sets.get(cname, set())),
                    "share_pct": round(class_counts.get(cname, 0) / max(1, len(self.dataset_records)) * 100.0, 1),
                }
                for cname in ["Meningioma", "Glioma", "Pituitary"]
            ],
            "charts": charts,
        }

    def get_analytics(self) -> dict[str, Any]:
        if self._analytics_cache is None:
            self._analytics_cache = self._load_analytics()
        return self._analytics_cache

    def get_chart_path(self, chart_id: str) -> Path:
        for ch in CHART_DEFINITIONS:
            if ch["id"] == chart_id:
                p = self.results_dir / ch["rel_path"]
                if p.exists():
                    return p
        raise FileNotFoundError(f"Grafik '{chart_id}' tidak ditemukan.")

    def get_health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "ready": True,
            "device": self.device.type,
            "device_name": self.device_name,
            "model_count": self.model_count,
            "dataset_slices": len(self.dataset_records),
            "dataset_patients": len({r["pid"] for r in self.dataset_records}),
            "default_config": DEFAULT_CONFIG,
            "prewarm_done": self.prewarm_done,
            "prewarm_error": self.prewarm_error,
        }

    def get_config(self) -> dict[str, Any]:
        return {
            "scenarios": SCENARIOS,
            "models": MODEL_NAMES,
            "embed_dims": EMBED_DIMS,
            "folds": FOLDS,
            "class_labels": self.class_names,
            "defaults": DEFAULT_CONFIG,
        }
