"""Modal.com deployment definition for NeuroRetrieve CBMIR Dashboard.

Deploys the FastAPI backend + prebuilt React 19 frontend on Modal with a GPU (T4),
reading 45 trained .pth models and 3,064 Figshare CE-MRI .mat slices from a persistent
Modal Volume (`neuroretrieve-data`).

Use a dedicated profile (`--profile neuroretrieve`) so existing default Modal profiles
remain completely untouched:
    .\\dashboard\\deploy_modal.ps1
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import modal

APP_NAME = "neuroretrieve"
VOLUME_NAME = "neuroretrieve-data"

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

MODAL_ENV = {
    "NEURORETRIEVE_DATA_DIR": "/vol/brain_tumor_data",
    "NEURORETRIEVE_MODELS_DIR": "/vol/saved_models",
    "NEURORETRIEVE_CACHE_DIR": "/vol/cache",
    "NEURORETRIEVE_RESULTS_DIR": "/app/results",
    "NEURORETRIEVE_LABELS_PATH": "/app/meta/class_labels.json",
    "NEURORETRIEVE_SPLITS_PATH": "/app/meta/fold_splits.json",
    "NEURORETRIEVE_FRONTEND_DIST": "/app/frontend/dist",
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "fastapi",
        "python-multipart",
        "uvicorn",
        "opencv-python-headless",
        "h5py",
        "numpy",
        "pandas",
        "Pillow",
        "scipy",
    )
    .add_local_dir(DASHBOARD_DIR / "backend", remote_path="/app/backend", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(DASHBOARD_DIR / "frontend" / "dist", remote_path="/app/frontend/dist")
    .add_local_dir(PROJECT_ROOT / "results", remote_path="/app/results", ignore=["*.pth", "*.pt"])
    .add_local_file(
        PROJECT_ROOT / "codeocean_capsule" / "data" / "class_labels.json",
        remote_path="/app/meta/class_labels.json",
    )
    .add_local_file(
        PROJECT_ROOT / "codeocean_capsule" / "data" / "fold_splits.json",
        remote_path="/app/meta/fold_splits.json",
    )
)


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="T4",
    cpu=2.0,
    memory=4096,
    timeout=900,
    env=MODAL_ENV,
)
def prepare_volume() -> dict:
    """Extract brainTumorDataPublic.zip on the Volume and warm initial cache + Fold 1 embeddings."""
    vol.reload()
    data_dir = Path("/vol/brain_tumor_data")
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path("/vol/brainTumorDataPublic.zip")

    existing_mats = list(data_dir.glob("*.mat"))
    if len(existing_mats) < 3000:
        if not zip_path.exists():
            raise FileNotFoundError(
                "/vol/brainTumorDataPublic.zip tidak ditemukan. Upload dulu dengan `modal volume put`."
            )
        print(f"Mengekstrak {zip_path} ke {data_dir}...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                name = Path(member.filename).name
                if name.lower().endswith(".mat"):
                    (data_dir / name).write_bytes(zf.read(member.filename))
                elif name.lower().endswith(".zip"):
                    from io import BytesIO

                    with zipfile.ZipFile(BytesIO(zf.read(member.filename)), "r") as inner:
                        for sub in inner.infolist():
                            if not sub.is_dir() and sub.filename.lower().endswith(".mat"):
                                (data_dir / Path(sub.filename).name).write_bytes(inner.read(sub.filename))

        existing_mats = list(data_dir.glob("*.mat"))
        print(f"Total file .mat setelah ekstraksi: {len(existing_mats)}", flush=True)
        if len(existing_mats) >= 3000 and zip_path.exists():
            zip_path.unlink()
            print("Menghapus arsip sementara brainTumorDataPublic.zip dari volume.", flush=True)

    sys.path.insert(0, "/app/backend")
    from cbmir_engine import CBMIREngine, DEFAULT_CONFIG

    eng = CBMIREngine(Path("/app"))
    eng._ensure_gallery_loaded(
        DEFAULT_CONFIG["scenario"],
        DEFAULT_CONFIG["model"],
        DEFAULT_CONFIG["fold"],
    )
    for sample in eng.get_samples(DEFAULT_CONFIG["fold"]):
        eng.ensure_thumbnail_webp(sample["idx"])

    vol.commit()
    return {
        "slices": len(eng.dataset_records),
        "models": eng.model_count,
        "device": eng.device_name,
    }


@app.function(
    image=image,
    volumes={"/vol": vol},
    gpu="T4",
    cpu=2.0,
    memory=4096,
    scaledown_window=180,
    max_containers=2,
    timeout=300,
    env=MODAL_ENV,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app(label="neuroretrieve")
def web():
    if "/app/backend" not in sys.path:
        sys.path.insert(0, "/app/backend")
    os.chdir("/app/backend")
    vol.reload()
    from app import app as fastapi_app

    return fastapi_app
