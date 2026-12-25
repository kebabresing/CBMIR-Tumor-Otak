"""Export standalone ONNX models, Fold 1 galleries, thumbnails, and evaluation assets
into `streamlit_app/assets/` for lightweight CPU deployment on Streamlit Community Cloud.

Reads strictly read-only from existing workspace directories without modifying them.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image as PILImage

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "dashboard" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from cbmir_engine import (  # noqa: E402
    CHART_DEFINITIONS,
    CBMIREngine,
    MODEL_REGISTRY,
    minmax_u8,
    preprocess_s3,
    resize_u8,
)

ASSETS_DIR = APP_DIR / "assets"
MODELS_OUT = ASSETS_DIR / "models"
GALLERIES_OUT = ASSETS_DIR / "galleries"
EVAL_OUT = ASSETS_DIR / "eval"

EXPORT_SPECS = [
    {
        "key": "resnet50_aug_fold1",
        "display_name": "Augmentation + ResNet50 (Best Base mAP 90.11%)",
        "scenario": "Augmentation",
        "model": "ResNet50",
        "fold": 1,
        "quantize": True,
    },
    {
        "key": "efficientnet_b0_orig_fold1",
        "display_name": "Original + EfficientNet-B0 (Best P@10 90.67%, mAP+RF 94.30%)",
        "scenario": "Original",
        "model": "EfficientNet-B0",
        "fold": 1,
        "quantize": False,
    },
]


class ExportWrapper(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, emb = self.inner(x)
        return logits, Fn.normalize(emb.float(), p=2, dim=1)


def quantize_int8(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(vecs), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(vecs / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_single_model(eng: CBMIREngine, spec: dict, sample_u8: np.ndarray) -> Path:
    key = spec["key"]
    pt_model = eng._get_model(spec["scenario"], spec["model"], spec["fold"]).cpu().eval()
    wrapped = ExportWrapper(pt_model).eval()

    mean_np = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std_np = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    x_np = np.repeat((sample_u8.astype(np.float32) / 255.0)[None, None, :, :], 3, axis=1)
    x_np = ((x_np - mean_np) / std_np).astype(np.float32)
    x_t = torch.from_numpy(x_np)

    with torch.no_grad():
        pt_logits, pt_emb = wrapped(x_t)
        pt_logits_np = pt_logits.numpy()
        pt_emb_np = pt_emb.numpy()

    fp32_path = MODELS_OUT / f"{key}_fp32.onnx"
    final_path = MODELS_OUT / f"{key}.onnx"
    torch.onnx.export(
        wrapped,
        (x_t,),
        str(fp32_path),
        input_names=["input"],
        output_names=["logits", "embedding"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    # Ensure self-contained single file
    onnx_model = onnx.load(str(fp32_path), load_external_data=True)
    onnx.save_model(onnx_model, str(fp32_path), save_as_external_data=False)
    data_sidecar = Path(str(fp32_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    if spec["quantize"]:
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(final_path),
            weight_type=QuantType.QUInt8,
        )
        sess = ort.InferenceSession(str(final_path), providers=["CPUExecutionProvider"])
        ort_logits, ort_emb = sess.run(["logits", "embedding"], {"input": x_np})
        cos_sim = float(np.sum(pt_emb_np[0] * ort_emb[0]))
        max_logit_diff = float(np.max(np.abs(pt_logits_np - ort_logits)))
        print(
            f"  {key} QUInt8 size={final_path.stat().st_size / (1024*1024):.2f} MB | "
            f"cos_parity={cos_sim:.6f}, max_logit_diff={max_logit_diff:.4f}"
        )
        if cos_sim < 0.99 and fp32_path.stat().st_size < 95 * 1024 * 1024:
            print(f"  WARN: cos_parity < 0.99, keeping FP32 ({fp32_path.stat().st_size / (1024*1024):.2f} MB) for {key}")
            shutil.move(str(fp32_path), str(final_path))
        else:
            fp32_path.unlink(missing_ok=True)
    else:
        shutil.move(str(fp32_path), str(final_path))
        sess = ort.InferenceSession(str(final_path), providers=["CPUExecutionProvider"])
        ort_logits, ort_emb = sess.run(["logits", "embedding"], {"input": x_np})
        cos_sim = float(np.sum(pt_emb_np[0] * ort_emb[0]))
        max_logit_diff = float(np.max(np.abs(pt_logits_np - ort_logits)))
        print(
            f"  {key} FP32 size={final_path.stat().st_size / (1024*1024):.2f} MB | "
            f"cos_parity={cos_sim:.6f}, max_logit_diff={max_logit_diff:.6f}"
        )

    pt_model.to(eng.device)
    assert final_path.stat().st_size < 95 * 1024 * 1024, f"{final_path.name} exceeds 95 MB!"
    return final_path


def main() -> None:
    t0 = time.perf_counter()
    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR)
    for d in [ASSETS_DIR, MODELS_OUT, GALLERIES_OUT, EVAL_OUT]:
        d.mkdir(parents=True, exist_ok=True)

    eng = CBMIREngine(PROJECT_ROOT)
    samples = eng.get_samples(1)
    sample0_raw = eng._read_raw_mat_image(samples[0]["idx"])
    sample0_u8 = resize_u8(minmax_u8(sample0_raw), 224)

    print("Extracting Fold 1 gallery embeddings via PyTorch/CUDA and packing Int8 galleries...")
    needed_thumb_indices: set[int] = {s["idx"] for s in samples}
    for spec in EXPORT_SPECS:
        gallery = eng._ensure_gallery_loaded(spec["scenario"], spec["model"], spec["fold"])
        g_idx = gallery["gallery_indices"]
        needed_thumb_indices.update(g_idx)

        embs_np = gallery["gallery_embs"].numpy().astype(np.float32)
        q_i8, scales = quantize_int8(embs_np)

        recs = [eng.dataset_records[i] for i in g_idx]
        np.savez_compressed(
            GALLERIES_OUT / f"{spec['key']}.npz",
            embs_i8=q_i8,
            scales=scales,
            gallery_idx=np.array(g_idx, dtype=np.int32),
            labels=np.array([r["label"] for r in recs], dtype=np.int32),
            pids=np.array([r["pid"] for r in recs]),
            filenames=np.array([r["filename"] for r in recs]),
            tumor_areas=np.array([r["tumor_area_pct"] for r in recs], dtype=np.float32),
        )
        print(f"  Saved {spec['key']}.npz: {len(g_idx)} gallery vectors")

    print("Exporting ONNX models (Fold 1)...")
    for spec in EXPORT_SPECS:
        export_single_model(eng, spec, sample0_u8)

    # Pack 192x192 WebP thumbnails for Fold 1 gallery + samples into single archive (.pack)
    pack_path = ASSETS_DIR / "thumbs.pack"
    print(f"Packing {len(needed_thumb_indices)} WebP thumbnails into {pack_path.name}...")
    with zipfile.ZipFile(pack_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx in sorted(needed_thumb_indices):
            thumb_p = eng.ensure_thumbnail_webp(idx)
            zf.write(thumb_p, arcname=f"{idx}.webp")
    print(f"  thumbs.pack size: {pack_path.stat().st_size / (1024*1024):.2f} MB")

    # Save Fold 1 curated samples metadata & class labels
    (ASSETS_DIR / "samples_fold1.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    (ASSETS_DIR / "class_labels.json").write_text(
        json.dumps({str(k): v for k, v in eng.class_names.items()}, indent=2),
        encoding="utf-8",
    )

    # Copy evaluation tables, summary, and 10 PNG charts
    for csv_name in ["table3_results.csv", "table4_per_class.csv", "table5_sota.csv"]:
        shutil.copy2(PROJECT_ROOT / "results" / csv_name, EVAL_OUT / csv_name)
    shutil.copy2(PROJECT_ROOT / "results" / "error_analysis" / "fold_summary.csv", EVAL_OUT / "fold_summary.csv")
    shutil.copy2(PROJECT_ROOT / "results" / "error_analysis" / "summary.json", EVAL_OUT / "summary.json")
    for ch in CHART_DEFINITIONS:
        src = PROJECT_ROOT / "results" / ch["rel_path"]
        if src.exists():
            shutil.copy2(src, EVAL_OUT / f"{ch['id']}.png")

    # Copy brand logo & favicon from dashboard
    pub_dir = PROJECT_ROOT / "dashboard" / "frontend" / "public"
    for img_name in ["logo.webp", "favicon.png"]:
        if (pub_dir / img_name).exists():
            shutil.copy2(pub_dir / img_name, ASSETS_DIR / img_name)

    total_mb = sum(p.stat().st_size for p in ASSETS_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"DONE in {time.perf_counter() - t0:.1f}s! Total streamlit_app/assets size: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
