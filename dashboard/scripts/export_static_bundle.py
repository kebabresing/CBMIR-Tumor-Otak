"""Export real PyTorch embeddings, softmax predictions, thumbnails, and analytics
for the 100% client-side Hugging Face Static Space build (`dashboard/hf_space`).

Extracts all 45 combinations (3 scenarios x 3 models x 5 folds) on CUDA/CPU
and stores per-vector Int8-quantized unit embeddings + Top-45 nearest gallery
candidates per curated test sample, preserving cosine similarity within < 0.0005.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image as PILImage

SCRIPT_DIR = Path(__file__).resolve().parent
DASHBOARD_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = DASHBOARD_DIR.parent
BACKEND_DIR = DASHBOARD_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from cbmir_engine import (  # noqa: E402
    CHART_DEFINITIONS,
    CBMIREngine,
    FOLDS,
    MODEL_NAMES,
    MODEL_REGISTRY,
    SCENARIOS,
    SCENARIO_SLUG,
    EMBED_DIMS,
    minmax_u8,
    preprocess_s3,
    resize_u8,
)

STATIC_ROOT = DASHBOARD_DIR / "frontend" / "public-static" / "static-data"
COMBOS_DIR = STATIC_ROOT / "combos"
THUMBS_DIR = STATIC_ROOT / "thumbs"
CHARTS_DIR = STATIC_ROOT / "charts"

TOP_POOL_PER_QUERY = 45


def quantize_int8(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric Int8 quantization for unit vectors."""
    max_abs = np.max(np.abs(vecs), axis=1).astype(np.float32)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(vecs / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


@torch.no_grad()
def extract_all_for_model(
    eng: CBMIREngine,
    tensor_all: torch.Tensor,
    scenario: str,
    model_name: str,
    fold: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract L2-normalized embeddings and softmax probabilities for all 3,064 slices."""
    model = eng._get_model(scenario, model_name, fold)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=eng.device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=eng.device).view(1, 3, 1, 1)

    n = tensor_all.size(0)
    bs = 128 if eng.device.type == "cuda" else 32
    embs_all: list[torch.Tensor] = []
    probs_all: list[torch.Tensor] = []

    for s in range(0, n, bs):
        xb = tensor_all[s : s + bs].to(eng.device).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        xb = (xb - mean_t) / std_t
        logits, emb = model(xb)
        embs_all.append(Fn.normalize(emb.float(), p=2, dim=1).cpu())
        probs_all.append(torch.softmax(logits.float(), dim=1).cpu())

    return torch.cat(embs_all, dim=0), torch.cat(probs_all, dim=0)


def main() -> None:
    t0 = time.perf_counter()
    if STATIC_ROOT.exists():
        shutil.rmtree(STATIC_ROOT)
    for d in [STATIC_ROOT, COMBOS_DIR, THUMBS_DIR, CHARTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    eng = CBMIREngine(PROJECT_ROOT)
    n_total = len(eng.dataset_records)
    print(f"Loaded index: {n_total} slices, device={eng.device_name}")

    # Load all raw images once and prepare original & S3 preprocessed tensors (uint8)
    print("Preparing 224x224 original & preprocessed tensors once in RAM...")
    orig_u8 = np.empty((n_total, 224, 224), dtype=np.uint8)
    prep_u8 = np.empty((n_total, 224, 224), dtype=np.uint8)
    raw_cache: list[np.ndarray] = []
    for i in range(n_total):
        raw = eng._read_raw_mat_image(i)
        raw_cache.append(raw)
        orig_u8[i] = resize_u8(minmax_u8(raw), 224)
        prep_u8[i] = resize_u8(preprocess_s3(raw), 224)

    orig_t = torch.from_numpy(orig_u8)
    prep_t = torch.from_numpy(prep_u8)

    # Precompute curated samples for folds 1..5
    samples_by_fold: dict[str, list[dict]] = {}
    referenced_slices: set[int] = set()
    for fold in FOLDS:
        f_samples = []
        for s in eng.get_samples(fold):
            referenced_slices.add(s["idx"])
            s_copy = dict(s)
            s_copy["thumbnail_url"] = f"./static-data/thumbs/{s['idx']}.webp"
            s_copy["full_url"] = f"./static-data/thumbs/{s['idx']}.webp"
            f_samples.append(s_copy)
        samples_by_fold[str(fold)] = f_samples

    # Export all 45 combinations
    combo_count = 0
    for scenario in SCENARIOS:
        tensor_src = prep_t if scenario == "Preprocess+Aug" else orig_t
        for model_name in MODEL_NAMES:
            for fold in FOLDS:
                t_c = time.perf_counter()
                embs_all, probs_all = extract_all_for_model(eng, tensor_src, scenario, model_name, fold)

                test_pids = eng.fold_test_pids[fold]
                gallery_idx = [r["idx"] for r in eng.dataset_records if r["pid"] not in test_pids]
                gallery_embs = embs_all[gallery_idx]

                curated_indices = [s["idx"] for s in samples_by_fold[str(fold)]]
                q_embs = embs_all[curated_indices]
                sims = torch.mm(q_embs, gallery_embs.T)

                pool_set: set[int] = set()
                for row_i in range(len(curated_indices)):
                    _, top_pos = torch.topk(sims[row_i], k=min(TOP_POOL_PER_QUERY, len(gallery_idx)))
                    for pos in top_pos.tolist():
                        pool_set.add(gallery_idx[pos])

                pool_indices = sorted(pool_set)
                referenced_slices.update(pool_indices)

                # Pack [queries (6) ; candidates (pool)] as Int8 binary
                all_pack_idx = curated_indices + pool_indices
                vecs_fp32 = embs_all[all_pack_idx].numpy()
                q_int8, scales = quantize_int8(vecs_fp32)

                slug = SCENARIO_SLUG[scenario]
                base_name = f"{slug}_{model_name}_fold{fold}"
                bin_path = COMBOS_DIR / f"{base_name}.bin"
                bin_path.write_bytes(q_int8.tobytes())

                queries_meta: dict[str, dict] = {}
                for qi, s_idx in enumerate(curated_indices):
                    p_vec = probs_all[s_idx].tolist()
                    best_i = int(np.argmax(p_vec))
                    probs_list = [
                        {
                            "label": c + 1,
                            "class_name": eng.class_names[c + 1],
                            "probability": round(float(p_vec[c]), 6),
                        }
                        for c in range(len(p_vec))
                    ]
                    queries_meta[str(s_idx)] = {
                        "vec_idx": qi,
                        "scale": round(float(scales[qi]), 8),
                        "predicted_class": eng.class_names[best_i + 1],
                        "confidence": round(float(p_vec[best_i]), 6),
                        "probabilities": probs_list,
                    }

                candidates_meta = []
                q_offset = len(curated_indices)
                for ci, g_idx in enumerate(pool_indices):
                    rec = eng.dataset_records[g_idx]
                    candidates_meta.append(
                        {
                            "vec_idx": q_offset + ci,
                            "scale": round(float(scales[q_offset + ci]), 8),
                            "gallery_idx": g_idx,
                            "filename": rec["filename"],
                            "label": rec["label"],
                            "class_name": rec["class_name"],
                            "pid": rec["pid"],
                            "tumor_area_pct": rec["tumor_area_pct"],
                        }
                    )

                meta_obj = {
                    "scenario": scenario,
                    "model": model_name,
                    "fold": fold,
                    "embed_dim": EMBED_DIMS[model_name],
                    "gallery_size": len(gallery_idx),
                    "bin_file": f"./static-data/combos/{base_name}.bin",
                    "queries": queries_meta,
                    "candidates": candidates_meta,
                }
                (COMBOS_DIR / f"{base_name}.json").write_text(
                    json.dumps(meta_obj, separators=(",", ":")),
                    encoding="utf-8",
                )
                combo_count += 1
                print(
                    f"  [{combo_count:2d}/45] {base_name}: pool={len(pool_indices)} "
                    f"bin={bin_path.stat().st_size / 1024:.1f} KB ({time.perf_counter() - t_c:.2f}s)"
                )

    # Export crisp 256x256 WebP thumbnails for every referenced slice
    print(f"Exporting {len(referenced_slices)} crisp 256x256 WebP thumbnails...")
    for idx in sorted(referenced_slices):
        u8 = resize_u8(minmax_u8(raw_cache[idx]), 256)
        PILImage.fromarray(u8, mode="L").save(THUMBS_DIR / f"{idx}.webp", format="WEBP", quality=84, method=6)

    # Copy all 10 PNG evaluation charts
    for ch in CHART_DEFINITIONS:
        src_p = PROJECT_ROOT / "results" / ch["rel_path"]
        if src_p.exists():
            shutil.copy2(src_p, CHARTS_DIR / f"{ch['id']}.png")

    # Export analytics.json with static chart URLs
    ana = json.loads(json.dumps(eng.get_analytics()))
    for ch in ana["charts"]:
        ch["url"] = f"./static-data/charts/{ch['id']}.png"
    (STATIC_ROOT / "analytics.json").write_text(json.dumps(ana, separators=(",", ":")), encoding="utf-8")
    (STATIC_ROOT / "samples.json").write_text(json.dumps(samples_by_fold, separators=(",", ":")), encoding="utf-8")
    (STATIC_ROOT / "meta.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "ready": True,
                "device": "wasm/js",
                "device_name": "Browser WebGL2 + Static Index",
                "model_count": 45,
                "dataset_slices": n_total,
                "dataset_patients": len({r["pid"] for r in eng.dataset_records}),
                "default_config": {
                    "scenario": "Augmentation",
                    "model": "ResNet50",
                    "fold": 1,
                    "top_k": 10,
                    "alpha": 1.0,
                    "beta": 1.0,
                    "gamma": 0.25,
                },
                "prewarm_done": True,
                "prewarm_error": None,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in STATIC_ROOT.rglob("*") if p.is_file())
    print(f"DONE in {time.perf_counter() - t0:.1f}s! Static bundle size: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
