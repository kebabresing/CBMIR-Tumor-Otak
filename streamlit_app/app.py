"""NeuroRetrieve — Standalone Streamlit CBMIR Application (ONNX Runtime CPU).

Visual & feature parity with the Hugging Face Static Space deployment
(https://rt5080s-neuroretrieve.static.hf.space/).
"""

from __future__ import annotations

import base64
import json
import time
import uuid
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import h5py
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image as PILImage

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
MODELS_DIR = ASSETS_DIR / "models"
GALLERIES_DIR = ASSETS_DIR / "galleries"
EVAL_DIR = ASSETS_DIR / "eval"
THUMBS_PACK = ASSETS_DIR / "thumbs.pack"

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

MODEL_OPTIONS = {
    "resnet50_aug_fold1": {
        "title": "Augmentation + ResNet50",
        "scenario": "Augmentation",
        "arch": "ResNet50",
        "badge": "Best Base mAP 90.11%",
        "dim": 2048,
    },
    "efficientnet_b0_orig_fold1": {
        "title": "Original + EfficientNet-B0",
        "scenario": "Original",
        "arch": "EfficientNet-B0",
        "badge": "Best P@10 90.67% · mAP+RF 94.30%",
        "dim": 1280,
    },
}

CHART_ITEMS = [
    (
        "mAP_comparison.png",
        "Hasil Utama",
        "Perbandingan mAP 9 Kombinasi Eksperimen",
        "Perbandingan mean Average Precision (mAP) seluruh 3 skenario × 3 arsitektur CNN pada 5-fold patient-level CV.",
    ),
    (
        "mAP_vs_RF.png",
        "Rocchio RF",
        "Peningkatan mAP Sebelum vs Sesudah Rocchio RF",
        "Dampak iterasi Rocchio Relevance Feedback terhadap mAP pada seluruh skenario dan arsitektur.",
    ),
    (
        "metrics_heatmap.png",
        "Hasil Utama",
        "Heatmap Metrik Retrieval Lengkap (P@5, P@10, mAP, mAP+RF)",
        "Matriks ringkas performa seluruh konfigurasi pada eksperimen Google Colab H100.",
    ),
    (
        "fig_confusion.png",
        "Error Analysis",
        "Confusion Matrix Top-10 Retrieval & Klasifikasi",
        "Analisis kekeliruan antar kelas tumor pada konfigurasi terbaik (Augmentation + ResNet50).",
    ),
    (
        "fig_tsne.png",
        "Error Analysis",
        "Visualisasi t-SNE Feature Embedding (2048-D)",
        "Proyeksi 2D sebaran vektor fitur ResNet50 (Augmentation) untuk Meningioma, Glioma, dan Pituitary.",
    ),
    (
        "fig_ap_distribution.png",
        "Error Analysis",
        "Distribusi Average Precision per Kelas Tumor",
        "Sebaran skor AP tiap query pada Meningioma, Glioma, dan Pituitary.",
    ),
    (
        "fig_ap_vs_tumor_size.png",
        "Error Analysis",
        "Korelasi Ukuran Tumor (%) vs Skor AP Retrieval",
        "Perbandingan performa retrieval pada kuartil ukuran tumor Kecil, Sedang, dan Besar.",
    ),
    (
        "fig_training_curves.png",
        "Pelatihan",
        "Kurva Pelatihan & Validasi 5-Fold CV",
        "Dinamika loss dan akurasi selama proses fine-tuning pada Google Colab H100.",
    ),
    (
        "fig_retrieval_examples.png",
        "Error Analysis",
        "Contoh Kualitatif Retrieval Berhasil vs Sulit",
        "Studi kasus query dengan AP tinggi dan query ambigu pada dataset Figshare CE-MRI.",
    ),
    (
        "sample_images.png",
        "Dataset",
        "Sampel Representatif Tiga Kelas Tumor CE-MRI",
        "Ilustrasi citra T1-weighted CE-MRI Meningioma, Glioma, dan Pituitary dari dataset Figshare.",
    ),
]

st.set_page_config(
    page_title="NeuroRetrieve — Brain Tumor CE-MRI Retrieval",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Obsidian Dark Design System matching Hugging Face Static Space (zero blur on medical images/charts)
st.markdown(
    """
    <style>
      .stApp {
        background: linear-gradient(180deg, #0a0a0c 0%, #09090b 100%);
        color: #f4f4f5;
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif;
      }
      header[data-testid="stHeader"] {
        background: transparent;
      }
      .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1520px;
      }
      .nr-dock {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
        background: rgba(17, 17, 19, 0.92);
        border: 1px solid rgba(255, 255, 255, 0.09);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.05);
        border-radius: 22px;
        padding: 0.65rem 1.1rem;
        margin-bottom: 0.95rem;
      }
      .nr-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
      }
      .nr-brand img {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        object-fit: contain;
        display: block;
      }
      .nr-brand-title {
        font-size: 0.96rem;
        font-weight: 600;
        color: #ffffff;
        line-height: 1.15;
        letter-spacing: -0.015em;
      }
      .nr-brand-sub {
        font-size: 0.72rem;
        color: #a1a1aa;
        line-height: 1.2;
      }
      .nr-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.34rem 0.85rem;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background: #161618;
        font-size: 0.75rem;
        font-weight: 500;
        color: #e4e4e7;
        font-variant-numeric: tabular-nums;
      }
      .nr-dot {
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background: #34d399;
        box-shadow: 0 0 8px rgba(52, 211, 153, 0.7);
      }
      .nr-surface {
        background-color: #111113;
        border: 1px solid rgba(255, 255, 255, 0.085);
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.04);
        border-radius: 22px;
        padding: 1.1rem 1.25rem;
      }
      .nr-tile {
        background-color: #161618;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 0.85rem 0.95rem;
      }
      .nr-preview-grid {
        min-height: 490px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 2rem;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.075);
        background-color: #111113;
        background-image:
          radial-gradient(circle at 50% 50%, rgba(59, 130, 246, 0.08) 0%, rgba(17, 17, 19, 0) 62%),
          linear-gradient(to right, rgba(255, 255, 255, 0.035) 1px, transparent 1px),
          linear-gradient(to bottom, rgba(255, 255, 255, 0.035) 1px, transparent 1px);
        background-size: 100% 100%, 36px 36px, 36px 36px;
      }
      .nr-badge-blue {
        display: inline-block;
        padding: 0.16rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        border: 1px solid rgba(59, 130, 246, 0.35);
        background-color: rgba(59, 130, 246, 0.12);
        color: #93c5fd;
        white-space: nowrap;
      }
      .nr-badge-neutral {
        display: inline-block;
        padding: 0.16rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 500;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background-color: #161618;
        color: #d4d4d8;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
      }
      .nr-badge-green {
        display: inline-block;
        padding: 0.14rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        border: 1px solid rgba(16, 185, 129, 0.35);
        background-color: rgba(16, 185, 129, 0.12);
        color: #6ee7b7;
        font-variant-numeric: tabular-nums;
      }
      .nr-badge-red {
        display: inline-block;
        padding: 0.14rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        border: 1px solid rgba(244, 63, 94, 0.35);
        background-color: rgba(244, 63, 94, 0.12);
        color: #fda4af;
        font-variant-numeric: tabular-nums;
      }
      .nr-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1rem;
      }
      @media (max-width: 900px) {
        .nr-kpi-grid {
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }
      }
      .nr-kpi-card {
        background-color: #111113;
        border: 1px solid rgba(255, 255, 255, 0.085);
        border-radius: 20px;
        padding: 1rem 1.15rem;
      }
      .nr-kpi-label {
        font-size: 0.76rem;
        font-weight: 500;
        color: #a1a1aa;
      }
      .nr-kpi-val {
        font-size: 1.7rem;
        font-weight: 700;
        margin-top: 0.2rem;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
      }
      .nr-kpi-sub {
        font-size: 0.75rem;
        color: #a1a1aa;
        margin-top: 0.2rem;
      }
      .nr-card {
        background-color: #161618;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        overflow: hidden;
        margin-bottom: 0.35rem;
      }
      .nr-card-rel {
        border-color: rgba(16, 185, 129, 0.75);
        box-shadow: 0 0 0 1px rgba(16, 185, 129, 0.25);
      }
      .nr-card-nonrel {
        border-color: rgba(244, 63, 94, 0.75);
        box-shadow: 0 0 0 1px rgba(244, 63, 94, 0.25);
      }
      .nr-card-imgwrap {
        position: relative;
        width: 100%;
        aspect-ratio: 1 / 1;
        background-color: #09090b;
      }
      .nr-card-imgwrap img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
      }
      .nr-rank-pill {
        position: absolute;
        top: 8px;
        left: 8px;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
        color: #ffffff;
        background: rgba(0, 0, 0, 0.76);
        border: 1px solid rgba(255, 255, 255, 0.16);
        font-variant-numeric: tabular-nums;
      }
      .nr-status-corner {
        position: absolute;
        top: 8px;
        right: 8px;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
      }
      .nr-card-body {
        padding: 0.65rem 0.75rem;
      }
      .nr-card-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.4rem;
      }
      .nr-card-meta {
        display: flex;
        justify-content: space-between;
        margin-top: 0.35rem;
        font-size: 0.72rem;
        color: #a1a1aa;
        font-variant-numeric: tabular-nums;
      }
      .nr-prob-row {
        margin-top: 0.35rem;
      }
      .nr-prob-head {
        display: flex;
        justify-content: space-between;
        font-size: 0.74rem;
        color: #d4d4d8;
        font-variant-numeric: tabular-nums;
      }
      .nr-prob-track {
        height: 6px;
        width: 100%;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        overflow: hidden;
        margin-top: 2px;
      }
      .nr-prob-fill {
        height: 100%;
        border-radius: 999px;
        background: #3b82f6;
      }
      .nr-chart-img {
        width: 100%;
        height: auto;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        background-color: #09090b;
        display: block;
      }
      .nr-link-btn {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.5rem 1rem;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        background: rgba(255, 255, 255, 0.07);
        color: #f4f4f5 !important;
        text-decoration: none !important;
        font-size: 0.82rem;
        font-weight: 600;
        transition: background-color 0.15s ease;
      }
      .nr-link-btn:hover {
        background: rgba(255, 255, 255, 0.13);
      }
      .nr-link-btn-blue {
        border-color: rgba(59, 130, 246, 0.45);
        background: rgba(37, 99, 235, 0.2);
        color: #bfdbfe !important;
      }
      .nr-link-btn-blue:hover {
        background: rgba(37, 99, 235, 0.34);
      }
      /* Segmented tab styling matching HF GlassTabs */
      div[data-testid="stTabs"] [role="tablist"] {
        background: #161618;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 999px;
        padding: 4px;
        gap: 4px;
        width: fit-content;
      }
      div[data-testid="stTabs"] [role="tab"] {
        border-radius: 999px;
        padding: 0.4rem 1.05rem;
        color: #a1a1aa;
        font-weight: 600;
        font-size: 0.84rem;
        border: 1px solid transparent;
      }
      div[data-testid="stTabs"] [aria-selected="true"] {
        background: #27272a;
        border: 1px solid rgba(255, 255, 255, 0.14);
        color: #ffffff !important;
      }
      div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
      div[data-testid="stTabs"] [data-baseweb="tab-border"] {
        display: none !important;
      }
      /* White primary button styling on Jalankan Pencarian */
      .nr-primary-wrap button[kind="primary"] {
        background-color: #ffffff !important;
        color: #09090b !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        border: none !important;
        height: 2.75rem !important;
      }
      .nr-primary-wrap button[kind="primary"]:hover {
        background-color: #e4e4e7 !important;
      }
      /* Blue Rocchio RF Re-rank button */
      .nr-blue-wrap button[kind="primary"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        border: none !important;
      }
      .nr-blue-wrap button[kind="primary"]:hover {
        background-color: #1d4ed8 !important;
      }
      .nr-sample-card {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.4rem;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        background: #161618;
      }
      .nr-sample-card.active {
        border-color: rgba(59, 130, 246, 0.85);
        background: rgba(59, 130, 246, 0.12);
        box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.28);
      }
      .nr-sample-card img {
        width: 40px;
        height: 40px;
        border-radius: 8px;
        object-fit: cover;
        background: #09090b;
        flex-shrink: 0;
      }
      .nr-sample-title {
        font-size: 0.78rem;
        font-weight: 600;
        color: #f4f4f5;
        line-height: 1.2;
      }
      .nr-sample-sub {
        font-size: 0.7rem;
        color: #a1a1aa;
        font-variant-numeric: tabular-nums;
      }
      .nr-section-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #ffffff;
        margin: 0 0 0.65rem 0;
      }
      .nr-flex-between {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.6rem;
        flex-wrap: wrap;
      }
      /* Styled native bordered containers matching .glass-surface */
      [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 22px !important;
        border-color: rgba(255, 255, 255, 0.085) !important;
        background-color: #111113 !important;
      }
      /* Welcome Page styles matching Hugging Face Static Space */
      .nr-welcome-hero {
        position: relative;
        border-radius: 26px;
        border: 1px solid rgba(255, 255, 255, 0.075);
        background-color: #09090b;
        background-image:
          radial-gradient(circle at 50% 34%, rgba(59, 130, 246, 0.13) 0%, rgba(59, 130, 246, 0.03) 34%, rgba(9, 9, 11, 0) 68%),
          linear-gradient(to right, rgba(255, 255, 255, 0.03) 1px, transparent 1px),
          linear-gradient(to bottom, rgba(255, 255, 255, 0.03) 1px, transparent 1px);
        background-size: 100% 100%, 40px 40px, 40px 40px;
        padding: 3.4rem 1.8rem 2.6rem 1.8rem;
        text-align: center;
        margin-bottom: 1.15rem;
      }
      .nr-marquee-wrap {
        width: min(460px, 94%);
        margin: 0 auto 1.4rem auto;
        overflow: hidden;
        border-radius: 999px;
        border: 1px solid rgba(59, 130, 246, 0.32);
        background: rgba(59, 130, 246, 0.1);
        padding: 0.36rem 0;
        -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 8%, #000 92%, transparent 100%);
        mask-image: linear-gradient(90deg, transparent 0%, #000 8%, #000 92%, transparent 100%);
      }
      .nr-marquee-track {
        display: flex;
        width: max-content;
        animation: nrMarquee 18s linear infinite;
        font-size: 0.75rem;
        font-weight: 500;
        color: #93c5fd;
        letter-spacing: 0.015em;
      }
      .nr-marquee-wrap:hover .nr-marquee-track {
        animation-play-state: paused;
      }
      @keyframes nrMarquee {
        from { transform: translateX(0); }
        to { transform: translateX(-50%); }
      }
      @media (prefers-reduced-motion: reduce) {
        .nr-marquee-track { animation: none; transform: none; }
      }
      .nr-welcome-title {
        font-size: clamp(2.6rem, 6vw, 4.15rem);
        font-weight: 700;
        letter-spacing: -0.035em;
        line-height: 1.05;
        color: #ffffff;
        margin: 0;
      }
      .nr-welcome-sub {
        max-width: 680px;
        margin: 0.95rem auto 0 auto !important;
        font-size: 0.98rem;
        line-height: 1.6;
        color: #d4d4d8;
        text-align: center !important;
      }
      .nr-cta-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: center;
        gap: 0.75rem;
        margin: 1.65rem auto 0 auto;
      }
      .nr-cta-white {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 0.5rem;
        height: 2.85rem;
        padding: 0 1.65rem;
        border-radius: 999px;
        background: #ffffff;
        color: #09090b !important;
        text-decoration: none !important;
        font-size: 0.9rem;
        font-weight: 600;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
        transition: background-color 0.15s ease, transform 0.15s ease;
        white-space: nowrap;
      }
      .nr-cta-white:hover {
        background: #e4e4e7;
        transform: translateY(-1px);
      }
      .nr-cta-clear {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        gap: 0.5rem;
        height: 2.85rem;
        padding: 0 1.65rem;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.16);
        background: rgba(255, 255, 255, 0.08);
        color: #f4f4f5 !important;
        text-decoration: none !important;
        font-size: 0.9rem;
        font-weight: 600;
        transition: background-color 0.15s ease, transform 0.15s ease;
        white-space: nowrap;
      }
      .nr-cta-clear:hover {
        background: rgba(255, 255, 255, 0.14);
        transform: translateY(-1px);
      }
      .nr-welcome-kpis {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.9rem;
        max-width: 940px;
        margin: 1.6rem auto 0 auto;
      }
      @media (max-width: 768px) {
        .nr-welcome-kpis {
          grid-template-columns: 1fr;
        }
      }
      .nr-welcome-footer {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        border-top: 1px solid rgba(255, 255, 255, 0.07);
        padding-top: 1rem;
        margin-top: 1.35rem;
        font-size: 0.76rem;
        color: #a1a1aa;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def b64_img_uri(raw_bytes: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"


def minmax_u8(image: np.ndarray) -> np.ndarray:
    f = image.astype(np.float64)
    return ((f - f.min()) / (f.max() - f.min() + 1e-8) * 255.0).astype(np.uint8)


def resize_u8(u8: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    interp = cv2.INTER_AREA if max(u8.shape) > size else cv2.INTER_LINEAR
    return cv2.resize(u8, (size, size), interpolation=interp)


@st.cache_resource
def load_class_labels() -> dict[int, str]:
    raw = json.loads((ASSETS_DIR / "class_labels.json").read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in raw.items()}


@st.cache_data
def load_samples() -> list[dict]:
    return json.loads((ASSETS_DIR / "samples_fold1.json").read_text(encoding="utf-8"))


@st.cache_resource
def get_thumbs_zip() -> zipfile.ZipFile:
    return zipfile.ZipFile(THUMBS_PACK, "r")


@st.cache_data(max_entries=512)
def read_thumb_bytes(idx: int) -> bytes:
    zf = get_thumbs_zip()
    return zf.read(f"{idx}.webp")


@st.cache_data(max_entries=32)
def read_file_bytes(path_str: str) -> bytes:
    return Path(path_str).read_bytes()


@st.cache_resource
def load_onnx_session(model_key: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(MODELS_DIR / f"{model_key}.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


@st.cache_resource
def load_gallery(model_key: str) -> dict:
    data = np.load(GALLERIES_DIR / f"{model_key}.npz", allow_pickle=False)
    embs = data["embs_i8"].astype(np.float32) * data["scales"][:, None]
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.clip(norms, 1e-12, None)
    return {
        "embs": embs,
        "gallery_idx": data["gallery_idx"].tolist(),
        "labels": data["labels"].tolist(),
        "pids": data["pids"].tolist(),
        "filenames": data["filenames"].tolist(),
        "tumor_areas": data["tumor_areas"].tolist(),
        "pos_map": {int(g): pos for pos, g in enumerate(data["gallery_idx"].tolist())},
    }


@st.cache_data
def load_eval_assets() -> dict:
    return {
        "table3": pd.read_csv(EVAL_DIR / "table3_results.csv"),
        "table4": pd.read_csv(EVAL_DIR / "table4_per_class.csv"),
        "table5": pd.read_csv(EVAL_DIR / "table5_sota.csv"),
        "folds": pd.read_csv(EVAL_DIR / "fold_summary.csv"),
        "summary": json.loads((EVAL_DIR / "summary.json").read_text(encoding="utf-8")),
    }


def run_onnx_inference(
    model_key: str, raw_gray: np.ndarray, class_names: dict[int, str]
) -> tuple[np.ndarray, list[dict], str, float]:
    u8 = resize_u8(minmax_u8(raw_gray), IMG_SIZE)
    x = np.repeat((u8.astype(np.float32) / 255.0)[None, None, :, :], 3, axis=1)
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)

    sess = load_onnx_session(model_key)
    logits, emb = sess.run(["logits", "embedding"], {"input": x})
    logits_1d = logits[0].astype(np.float64)
    exp_l = np.exp(logits_1d - np.max(logits_1d))
    probs = (exp_l / np.sum(exp_l)).tolist()

    q_emb = emb[0].astype(np.float32)
    q_emb = q_emb / max(1e-12, float(np.linalg.norm(q_emb)))

    best_i = int(np.argmax(probs))
    prob_list = [
        {"label": i + 1, "class_name": class_names[i + 1], "probability": float(probs[i])}
        for i in range(len(probs))
    ]
    return q_emb, prob_list, class_names[best_i + 1], float(probs[best_i])


def rank_gallery(
    q_emb: np.ndarray,
    gallery: dict,
    class_names: dict[int, str],
    top_k: int,
    query_label: int | None,
    prev_ranks: dict[int, int] | None = None,
    prev_sims: dict[int, float] | None = None,
) -> tuple[list[dict], dict, dict[int, int], dict[int, float]]:
    sims = gallery["embs"] @ q_emb
    order = np.argsort(-sims)
    g_ids = gallery["gallery_idx"]

    all_ranks = {int(g_ids[pos]): rank for rank, pos in enumerate(order.tolist(), start=1)}
    all_sims = {int(g_ids[pos]): float(sims[pos]) for pos in order.tolist()}

    results = []
    class_counts = {name: 0 for name in class_names.values()}
    matches = 0

    for rank_i, pos in enumerate(order[:top_k].tolist(), start=1):
        g_idx = int(g_ids[pos])
        lbl = int(gallery["labels"][pos])
        cname = class_names.get(lbl, f"Class {lbl}")
        class_counts[cname] = class_counts.get(cname, 0) + 1
        is_match = (lbl == query_label) if query_label is not None else None
        if is_match:
            matches += 1

        sim_val = float(sims[pos])
        prev_r = prev_ranks.get(g_idx) if prev_ranks else None
        prev_s = prev_sims.get(g_idx) if prev_sims else None
        rank_delta = (prev_r - rank_i) if prev_r is not None else None
        sim_delta = (sim_val - prev_s) if prev_s is not None else None

        results.append(
            {
                "rank": rank_i,
                "gallery_idx": g_idx,
                "filename": str(gallery["filenames"][pos]),
                "pid": str(gallery["pids"][pos]),
                "label": lbl,
                "class_name": cname,
                "tumor_area_pct": float(gallery["tumor_areas"][pos]),
                "similarity": sim_val,
                "is_match": is_match,
                "previous_rank": prev_r,
                "rank_delta": rank_delta,
                "similarity_delta": sim_delta,
            }
        )

    top_class = max(class_counts.items(), key=lambda kv: kv[1])[0]
    consensus = {
        "top_class": top_class,
        "count": class_counts[top_class],
        "total": len(results),
        "precision_at_k": (matches / len(results)) if (query_label is not None and results) else None,
    }
    return results, consensus, all_ranks, all_sims


def parse_uploaded_file(uploaded_file, class_names: dict[int, str]) -> tuple[np.ndarray, dict]:
    raw_bytes = uploaded_file.getvalue()
    ext = Path(uploaded_file.name).suffix.lower()
    if ext == ".mat":
        with h5py.File(BytesIO(raw_bytes), "r") as f:
            if "cjdata" not in f:
                raise ValueError("File .mat tidak memiliki grup 'cjdata'.")
            cj = f["cjdata"]
            raw_gray = np.array(cj["image"][:]).T
            gt_label = int(cj["label"][0, 0]) if "label" in cj else None
            pid = "".join(chr(int(c)) for c in cj["PID"][:].flatten()).strip() if "PID" in cj else None
            area_pct = None
            if "tumorMask" in cj:
                mask = np.array(cj["tumorMask"][:]).T.astype(bool)
                area_pct = float(mask.sum() / mask.size * 100.0)
            return raw_gray, {
                "filename": uploaded_file.name,
                "label": gt_label,
                "class_name": class_names.get(gt_label) if gt_label else None,
                "pid": pid,
                "tumor_area_pct": area_pct,
            }
    im = PILImage.open(BytesIO(raw_bytes)).convert("L")
    return np.array(im), {
        "filename": uploaded_file.name,
        "label": None,
        "class_name": None,
        "pid": None,
        "tumor_area_pct": None,
    }


def apply_rocchio_callback(class_names: dict[int, str]) -> None:
    sess = st.session_state.get("nr_search")
    if not sess:
        return
    qid = sess["query_id"]
    active_res = sess["reranked"]["results"] if sess["reranked"] else sess["results"]
    rel_ids = [r["gallery_idx"] for r in active_res if st.session_state.get(f"rel_{qid}_{r['gallery_idx']}", False)]
    nonrel_ids = [
        r["gallery_idx"]
        for r in active_res
        if st.session_state.get(f"nonrel_{qid}_{r['gallery_idx']}", False) and r["gallery_idx"] not in rel_ids
    ]
    if not rel_ids and not nonrel_ids:
        return

    alpha = float(st.session_state.get(f"alpha_{qid}", 1.0))
    beta = float(st.session_state.get(f"beta_{qid}", 1.0))
    gamma = float(st.session_state.get(f"gamma_{qid}", 0.25))

    t_rf = time.perf_counter()
    gallery = load_gallery(sess["model_key"])
    pos_map = gallery["pos_map"]
    embs = gallery["embs"]

    q_new = alpha * sess["q_emb"].copy()
    rel_pos = [pos_map[i] for i in rel_ids if i in pos_map]
    nonrel_pos = [pos_map[i] for i in nonrel_ids if i in pos_map]
    if rel_pos:
        q_new = q_new + beta * embs[rel_pos].mean(axis=0)
    if nonrel_pos:
        q_new = q_new - gamma * embs[nonrel_pos].mean(axis=0)
    q_new = q_new / max(1e-12, float(np.linalg.norm(q_new)))

    rf_res, rf_cons, _, _ = rank_gallery(
        q_emb=q_new.astype(np.float32),
        gallery=gallery,
        class_names=class_names,
        top_k=sess["top_k"],
        query_label=sess["q_info"]["label"],
        prev_ranks=sess["init_ranks"],
        prev_sims=sess["init_sims"],
    )
    init_p = sess["init_p_at_k"]
    new_p = rf_cons["precision_at_k"]
    p_delta = (new_p - init_p) if (init_p is not None and new_p is not None) else None
    sess["reranked"] = {
        "results": rf_res,
        "consensus": rf_cons,
        "precision_delta": p_delta,
        "latency_ms": (time.perf_counter() - t_rf) * 1000.0,
    }


def reset_rocchio_callback() -> None:
    sess = st.session_state.get("nr_search")
    if not sess:
        return
    qid = sess["query_id"]
    active_res = sess["reranked"]["results"] if sess["reranked"] else sess["results"]
    for r in active_res:
        st.session_state[f"rel_{qid}_{r['gallery_idx']}"] = False
        st.session_state[f"nonrel_{qid}_{r['gallery_idx']}"] = False
    sess["reranked"] = None


def render_header() -> None:
    logo_p = ASSETS_DIR / "logo.webp"
    logo_html = ""
    if logo_p.exists():
        uri = b64_img_uri(read_file_bytes(str(logo_p)), "image/webp")
        logo_html = f'<img src="{uri}" alt="NeuroRetrieve Logo" />'
    st.markdown(
        f"""
        <div class="nr-dock">
          <div class="nr-brand">
            {logo_html}
            <div>
              <div class="nr-brand-title">NeuroRetrieve</div>
              <div class="nr-brand-sub">CE-MRI CBMIR · Brain Tumor Retrieval &amp; Rocchio RF</div>
            </div>
          </div>
          <div class="nr-status-pill">
            <span class="nr-dot"></span>
            <span>ONNX CPU · 2 Model · 2.451 Galeri</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_retrieval_tab(class_names: dict[int, str], samples: list[dict]) -> None:
    col_left, col_right = st.columns([1.02, 2.42], gap="medium")

    if "nr_selected_sample" not in st.session_state and samples:
        st.session_state["nr_selected_sample"] = samples[0]["idx"]

    with col_left:
        with st.container(border=True):
            st.markdown(
                """
                <div class="nr-flex-between" style="margin-bottom:0.55rem;">
                  <span class="nr-section-title" style="margin:0;">Query MRI</span>
                  <span class="nr-badge-neutral">224×224 · Cosine</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            input_mode = st.radio(
                "Sumber Citra Query",
                options=["Sampel Uji Fold 1", "Upload MRI"],
                horizontal=True,
                label_visibility="collapsed",
            )

            selected_sample = None
            uploaded = None
            active_preview_uri = None

            if input_mode == "Sampel Uji Fold 1":
                idx_map = {s["idx"]: s for s in samples}
                chosen_idx = st.session_state.get("nr_selected_sample", samples[0]["idx"])
                if chosen_idx not in idx_map:
                    chosen_idx = samples[0]["idx"]

                st.caption("Sampel Uji Fold 1 · 6 irisan test-split")
                for row_s in range(0, len(samples), 2):
                    sc1, sc2 = st.columns(2, gap="small")
                    for c_box, s in zip([sc1, sc2], samples[row_s : row_s + 2]):
                        is_active = s["idx"] == chosen_idx
                        thumb_uri = b64_img_uri(read_thumb_bytes(s["idx"]), "image/webp")
                        active_cls = "active" if is_active else ""
                        with c_box:
                            st.markdown(
                                f"""
                                <div class="nr-sample-card {active_cls}">
                                  <img src="{thumb_uri}" alt="{s['class_name']}" />
                                  <div style="min-width:0;">
                                    <div class="nr-sample-title">{s['class_name']}</div>
                                    <div class="nr-sample-sub">{s['filename']}</div>
                                  </div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                            if st.button(
                                "Dipilih" if is_active else "Pilih",
                                key=f"pick_{s['idx']}",
                                use_container_width=True,
                                disabled=is_active,
                            ):
                                st.session_state["nr_selected_sample"] = s["idx"]
                                st.rerun()

                selected_sample = idx_map[chosen_idx]
                active_preview_uri = b64_img_uri(read_thumb_bytes(selected_sample["idx"]), "image/webp")
            else:
                uploaded = st.file_uploader(
                    "Unggah Citra MRI (.png, .jpg, .webp, .mat)",
                    type=["png", "jpg", "jpeg", "webp", "mat"],
                    help="Mendukung gambar grayscale/RGB (.png, .jpg, .webp) maupun file .mat Figshare CE-MRI.",
                )
                if uploaded is not None and Path(uploaded.name).suffix.lower() != ".mat":
                    mime = "image/png" if uploaded.name.lower().endswith(".png") else "image/jpeg"
                    active_preview_uri = b64_img_uri(uploaded.getvalue(), mime)
                    st.markdown(
                        f'<img src="{active_preview_uri}" alt="Upload preview" style="width:140px;height:140px;object-fit:contain;border-radius:12px;border:1px solid rgba(255,255,255,0.1);background:#09090b;" />',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"File: {uploaded.name} ({len(uploaded.getvalue())/1024:.0f} KB)")

            model_key = st.radio(
                "Arsitektur & Skenario (Fold 1)",
                options=list(MODEL_OPTIONS.keys()),
                format_func=lambda k: f"{MODEL_OPTIONS[k]['title']} · {MODEL_OPTIONS[k]['badge']}",
            )
            model_meta = MODEL_OPTIONS[model_key]

            top_k = st.slider("Jumlah Top-K Retrieval", min_value=5, max_value=20, value=10, step=1)

            st.markdown('<div class="nr-primary-wrap">', unsafe_allow_html=True)
            run_btn = st.button("Jalankan Pencarian", type="primary", use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

            if run_btn:
                t0 = time.perf_counter()
                try:
                    if input_mode == "Sampel Uji Fold 1" and selected_sample is not None:
                        raw_bytes = read_thumb_bytes(selected_sample["idx"])
                        raw_img = np.array(PILImage.open(BytesIO(raw_bytes)).convert("L"))
                        q_info = {
                            "filename": selected_sample["filename"],
                            "label": selected_sample["label"],
                            "class_name": selected_sample["class_name"],
                            "pid": selected_sample["pid"],
                            "tumor_area_pct": selected_sample["tumor_area_pct"],
                            "preview_bytes": raw_bytes,
                        }
                    elif uploaded is not None:
                        raw_img, q_meta = parse_uploaded_file(uploaded, class_names)
                        buf = BytesIO()
                        PILImage.fromarray(resize_u8(minmax_u8(raw_img), 256), mode="L").save(
                            buf, format="WEBP", quality=85
                        )
                        q_info = {**q_meta, "preview_bytes": buf.getvalue()}
                    else:
                        st.warning("Unggah file citra MRI terlebih dahulu.")
                        st.stop()

                    gallery = load_gallery(model_key)
                    q_emb, probs, pred_cls, conf = run_onnx_inference(model_key, raw_img, class_names)
                    results, consensus, init_ranks, init_sims = rank_gallery(
                        q_emb=q_emb,
                        gallery=gallery,
                        class_names=class_names,
                        top_k=top_k,
                        query_label=q_info["label"],
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    st.session_state["nr_search"] = {
                        "query_id": uuid.uuid4().hex[:10],
                        "model_key": model_key,
                        "scenario": model_meta["scenario"],
                        "arch": model_meta["arch"],
                        "dim": model_meta["dim"],
                        "top_k": top_k,
                        "q_emb": q_emb,
                        "q_info": q_info,
                        "probs": probs,
                        "pred_class": pred_cls,
                        "confidence": conf,
                        "init_ranks": init_ranks,
                        "init_sims": init_sims,
                        "init_p_at_k": consensus["precision_at_k"],
                        "results": results,
                        "consensus": consensus,
                        "reranked": None,
                        "latency_ms": latency_ms,
                    }
                except Exception as exc:
                    st.error(f"Gagal memproses pencarian: {exc}")

    with col_right:
        sess = st.session_state.get("nr_search")
        with st.container(border=True):
            if not sess:
                st.markdown(
                    f"""
                    <div class="nr-flex-between" style="padding-bottom:0.7rem;border-bottom:1px solid rgba(255,255,255,0.08);margin-bottom:0.85rem;">
                      <span class="nr-section-title" style="margin:0;">Preview</span>
                      <div style="display:flex;gap:0.4rem;flex-wrap:wrap;">
                        <span class="nr-badge-neutral">{model_meta['scenario']}</span>
                        <span class="nr-badge-blue">{model_meta['arch']} · Fold 1</span>
                      </div>
                    </div>
                    <div class="nr-preview-grid">
                      {f'<img src="{active_preview_uri}" alt="Preview MRI" style="width:210px;height:210px;object-fit:contain;border-radius:16px;border:1px solid rgba(255,255,255,0.12);background:#09090b;margin-bottom:1.15rem;" />' if active_preview_uri else ''}
                      <p style="color:#d4d4d8;font-size:0.88rem;max-width:460px;line-height:1.55;margin:0;">
                        Citra query dan konfigurasi <strong style="color:#fff;">{model_meta['scenario']}</strong> +
                        <strong style="color:#93c5fd;">{model_meta['arch']}</strong> (Fold 1) siap dijalankan.
                        Tekan <strong style="color:#fff;">Jalankan Pencarian</strong> untuk mengekstrak embedding ONNX
                        dan menghitung peringkat cosine similarity.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                return

            active_res = sess["reranked"]["results"] if sess["reranked"] else sess["results"]
            active_cons = sess["reranked"]["consensus"] if sess["reranked"] else sess["consensus"]
            active_latency = sess["reranked"]["latency_ms"] if sess["reranked"] else sess["latency_ms"]
            lat_label = f"{active_latency:.1f} ms RF" if sess["reranked"] else f"{active_latency:.1f} ms"
            qid = sess["query_id"]

            # Right Panel Header
            st.markdown(
                f"""
                <div class="nr-flex-between" style="padding-bottom:0.7rem;border-bottom:1px solid rgba(255,255,255,0.08);margin-bottom:0.85rem;">
                  <div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap;">
                    <span class="nr-section-title" style="margin:0;">Hasil Retrieval &amp; Klasifikasi</span>
                    <span class="nr-badge-neutral">{lat_label} · Galeri 2.451</span>
                  </div>
                  <div style="display:flex;gap:0.4rem;flex-wrap:wrap;">
                    <span class="nr-badge-neutral">{sess['scenario']}</span>
                    <span class="nr-badge-blue">{sess['arch']} · Fold 1</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Summary Banner matching HF RetrievalWorkspace (single-line HTML to avoid Markdown indented code blocks)
            q_uri = b64_img_uri(sess["q_info"]["preview_bytes"], "image/webp")
            prob_bars_html = "".join(
                f'<div class="nr-prob-row">'
                f'<div class="nr-prob-head"><span>{pr["class_name"]}</span><span><strong>{pr["probability"]*100:.1f}%</strong></span></div>'
                f'<div class="nr-prob-track"><div class="nr-prob-fill" style="width:{max(2.0, pr["probability"]*100):.1f}%;"></div></div>'
                f'</div>'
                for pr in sess["probs"]
            )
            gt_html = (
                f'<span style="font-size:0.76rem;color:#a1a1aa;">Ground Truth: <strong style="color:#e4e4e7;">{sess["q_info"]["class_name"]}</strong></span>'
                if sess["q_info"]["class_name"]
                else '<span style="font-size:0.76rem;color:#a1a1aa;">Upload Bebas</span>'
            )
            p_val = active_cons["precision_at_k"]
            p_str = f"{p_val*100:.1f}%" if p_val is not None else "Upload Bebas"
            if sess["reranked"] and sess["reranked"]["precision_delta"] is not None:
                pd_val = sess["reranked"]["precision_delta"] * 100
                pd_color = "#34d399" if pd_val >= 0 else "#fb7185"
                p_sub = f'<span style="font-size:0.75rem;color:{pd_color};font-weight:600;font-variant-numeric:tabular-nums;">RF {pd_val:+.1f} poin</span>'
            else:
                p_sub = f'<span style="font-size:0.75rem;color:#a1a1aa;font-variant-numeric:tabular-nums;">Dim {sess["dim"]}</span>'

            summary_html = (
                '<div class="nr-tile" style="display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,0.65fr) minmax(0,0.65fr);gap:0.9rem;align-items:center;margin-bottom:0.8rem;">'
                '<div style="display:flex;gap:0.85rem;align-items:flex-start;min-width:0;">'
                f'<img src="{q_uri}" alt="Query MRI" style="width:86px;height:86px;object-fit:contain;border-radius:12px;border:1px solid rgba(255,255,255,0.1);background:#09090b;flex-shrink:0;" />'
                '<div style="flex:1;min-width:0;">'
                '<div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.25rem;">'
                f'<span class="nr-badge-blue">Prediksi: {sess["pred_class"]}</span>'
                f'<span style="font-size:0.88rem;font-weight:700;color:#fff;font-variant-numeric:tabular-nums;">{sess["confidence"]*100:.1f}%</span>'
                f'{gt_html}'
                '</div>'
                f'{prob_bars_html}'
                '</div></div>'
                '<div style="background:#111113;border-radius:12px;padding:0.7rem 0.85rem;border:1px solid rgba(255,255,255,0.06);">'
                f'<div style="font-size:0.72rem;color:#a1a1aa;">Konsensus Top-{sess["top_k"]}</div>'
                f'<div style="font-size:1.05rem;font-weight:700;color:#fff;margin-top:0.1rem;">{active_cons["top_class"]}</div>'
                f'<div style="font-size:0.74rem;color:#60a5fa;font-variant-numeric:tabular-nums;">{active_cons["count"]}/{active_cons["total"]} kandidat sepakat</div>'
                '</div>'
                '<div style="background:#111113;border-radius:12px;padding:0.7rem 0.85rem;border:1px solid rgba(255,255,255,0.06);">'
                f'<div style="font-size:0.72rem;color:#a1a1aa;">Precision@{sess["top_k"]}</div>'
                f'<div style="font-size:1.05rem;font-weight:700;color:#7dd3fc;margin-top:0.1rem;font-variant-numeric:tabular-nums;">{p_str}</div>'
                f'{p_sub}'
                '</div></div>'
            )
            st.markdown(summary_html, unsafe_allow_html=True)

            # Rocchio Relevance Feedback Toolbar
            rel_ids = [
                r["gallery_idx"]
                for r in active_res
                if st.session_state.get(f"rel_{qid}_{r['gallery_idx']}", False)
            ]
            nonrel_ids = [
                r["gallery_idx"]
                for r in active_res
                if st.session_state.get(f"nonrel_{qid}_{r['gallery_idx']}", False)
                and r["gallery_idx"] not in rel_ids
            ]

            tb1, tb2, tb3 = st.columns([2.25, 1.15, 0.75], vertical_alignment="center")
            tb1.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;font-size:0.8rem;">
                  <strong style="color:#fff;">Rocchio Relevance Feedback</strong>
                  <span class="nr-badge-green">Relevan: {len(rel_ids)}</span>
                  <span class="nr-badge-red">Tidak Relevan: {len(nonrel_ids)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with tb2:
                st.markdown('<div class="nr-blue-wrap">', unsafe_allow_html=True)
                st.button(
                    "Re-rank (Rocchio RF)",
                    type="primary",
                    disabled=(len(rel_ids) == 0 and len(nonrel_ids) == 0),
                    use_container_width=True,
                    on_click=apply_rocchio_callback,
                    args=(class_names,),
                )
                st.markdown("</div>", unsafe_allow_html=True)
            with tb3:
                st.button("Reset", use_container_width=True, on_click=reset_rocchio_callback)

            with st.expander("Parameter RF (α, β, γ)", expanded=False):
                ca, cb, cg = st.columns(3)
                ca.slider("Bobot Query (α)", 0.0, 2.0, 1.0, 0.05, key=f"alpha_{qid}")
                cb.slider("Bobot Relevan (β)", 0.0, 2.0, 1.0, 0.05, key=f"beta_{qid}")
                cg.slider("Bobot Negatif (γ)", 0.0, 1.0, 0.25, 0.05, key=f"gamma_{qid}")

            # Top-K Grid (4 cards per row with overlay badges matching HF)
            for row_start in range(0, len(active_res), 4):
                cols = st.columns(4, gap="medium")
                for col_i, item in enumerate(active_res[row_start : row_start + 4]):
                    with cols[col_i]:
                        g_idx = item["gallery_idx"]
                        is_rel = bool(st.session_state.get(f"rel_{qid}_{g_idx}", False))
                        is_nonrel = bool(st.session_state.get(f"nonrel_{qid}_{g_idx}", False))
                        card_mod = "nr-card-rel" if is_rel else ("nr-card-nonrel" if is_nonrel else "")

                        if item["rank_delta"] is not None:
                            if item["rank_delta"] > 0:
                                corner_style = "background:rgba(16,185,129,0.22);border:1px solid rgba(16,185,129,0.5);color:#6ee7b7;"
                                corner_txt = f"+{item['rank_delta']}"
                            elif item["rank_delta"] < 0:
                                corner_style = "background:rgba(244,63,94,0.22);border:1px solid rgba(244,63,94,0.5);color:#fda4af;"
                                corner_txt = f"{item['rank_delta']}"
                            else:
                                corner_style = "background:rgba(0,0,0,0.65);border:1px solid rgba(255,255,255,0.16);color:#d4d4d8;"
                                corner_txt = "Tetap"
                        elif item["is_match"] is True:
                            corner_style = "background:rgba(6,78,59,0.85);border:1px solid rgba(16,185,129,0.45);color:#6ee7b7;"
                            corner_txt = "Cocok"
                        elif item["is_match"] is False:
                            corner_style = "background:rgba(120,53,15,0.85);border:1px solid rgba(245,158,11,0.45);color:#fcd34d;"
                            corner_txt = "Beda"
                        else:
                            corner_style = ""
                            corner_txt = ""

                        corner_html = (
                            f'<span class="nr-status-corner" style="{corner_style}">{corner_txt}</span>'
                            if corner_txt
                            else ""
                        )
                        img_uri = b64_img_uri(read_thumb_bytes(g_idx), "image/webp")
                        st.markdown(
                            f"""
                            <div class="nr-card {card_mod}">
                              <div class="nr-card-imgwrap">
                                <img src="{img_uri}" alt="Rank {item['rank']} {item['class_name']}" />
                                <span class="nr-rank-pill">#{item['rank']}</span>
                                {corner_html}
                              </div>
                              <div class="nr-card-body">
                                <div class="nr-card-row">
                                  <span class="nr-badge-blue">{item['class_name']}</span>
                                  <span style="font-size:0.78rem;font-weight:700;color:#f4f4f5;font-variant-numeric:tabular-nums;">{item['similarity']:.4f}</span>
                                </div>
                                <div class="nr-card-meta">
                                  <span>PID {item['pid']}</span>
                                  <span>Area {item['tumor_area_pct']:.1f}%</span>
                                </div>
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        c1, c2 = st.columns(2)
                        c1.checkbox("Relevan", key=f"rel_{qid}_{g_idx}")
                        c2.checkbox("Tidak", key=f"nonrel_{qid}_{g_idx}")


def render_analytics_tab(ev: dict) -> None:
    summary = ev["summary"]
    overall = summary["overall"]
    st.markdown(
        f"""
        <div class="nr-kpi-grid">
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">mAP Terbaik (Base)</div>
            <div class="nr-kpi-val" style="color:#60a5fa;">90.11%</div>
            <div class="nr-kpi-sub">Augmentation + ResNet50</div>
          </div>
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">mAP + Rocchio RF</div>
            <div class="nr-kpi-val" style="color:#7dd3fc;">94.30%</div>
            <div class="nr-kpi-sub">Original + EfficientNet-B0</div>
          </div>
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">Precision@10 Terbaik</div>
            <div class="nr-kpi-val" style="color:#ffffff;">90.67%</div>
            <div class="nr-kpi-sub">Original + EfficientNet-B0</div>
          </div>
          <div class="nr-kpi-card">
            <div class="nr-kpi-label">Akurasi Classifier Head</div>
            <div class="nr-kpi-val" style="color:#6ee7b7;">{overall['cls_acc']*100:.2f}%</div>
            <div class="nr-kpi-sub">3.064 slice · 233 pasien</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="margin-bottom:0.45rem;">
          <h2 style="margin:0;font-size:1.15rem;font-weight:600;color:#fff;">Evaluasi &amp; Error Analysis</h2>
          <p style="margin:0.15rem 0 0 0;font-size:0.78rem;color:#a1a1aa;">
            Seluruh angka bersumber langsung dari keluaran Google Colab H100 &amp; kapsul Code Ocean (DOI: 10.24433/CO.9065907.v1).
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sub_tables, sub_dataset, sub_charts = st.tabs(["Tabel & Ringkasan", "Detail Dataset", "Grafik Evaluasi"])

    with sub_tables:
        with st.container(border=True):
            st.markdown(
                """
                <div class="nr-flex-between" style="margin-bottom:0.5rem;">
                  <span class="nr-section-title" style="margin:0;">Tabel 3 — Perbandingan Performa Retrieval 9 Kombinasi Eksperimen (5-Fold CV)</span>
                  <span class="nr-badge-blue">Terbaik Base mAP: Augmentation + ResNet50 (90.11%)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(ev["table3"], use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown('<span class="nr-section-title">Tabel 4 — Performa Per Kelas (Augmentation + ResNet50)</span>', unsafe_allow_html=True)
                st.dataframe(ev["table4"], use_container_width=True, hide_index=True)
        with c2:
            with st.container(border=True):
                st.markdown('<span class="nr-section-title">Tabel 5 — Perbandingan dengan Penelitian Terdahulu</span>', unsafe_allow_html=True)
                st.dataframe(ev["table5"], use_container_width=True, hide_index=True)

        with st.container(border=True):
            st.markdown('<span class="nr-section-title">Detail 5-Fold Patient-Level CV (Augmentation + ResNet50)</span>', unsafe_allow_html=True)
            fold_disp = ev["folds"].copy()
            for col in ["mAP", "P@10", "mAP_RF", "cls_acc"]:
                fold_disp[col] = (fold_disp[col] * 100.0).round(2)
            st.dataframe(fold_disp, use_container_width=True, hide_index=True)

    with sub_dataset:
        dedup = summary["dedup"]
        pc = summary["per_class"]
        c1, c2 = st.columns([1.0, 1.35], gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown('<span class="nr-section-title">Distribusi &amp; Deduplikasi Dataset</span>', unsafe_allow_html=True)
                st.caption(
                    f"Audit perceptual hash (pHash): {dedup['n_loaded']} slice dimuat, "
                    f"{dedup['n_shared_hash']} duplikat lintas-pasien, {dedup['n_clean']} slice bersih (233 pasien unik)."
                )
                total_slices = sum(pc[c]["n_query"] for c in ["Meningioma", "Glioma", "Pituitary"])
                for cls in ["Meningioma", "Glioma", "Pituitary"]:
                    share = pc[cls]["n_query"] / max(1, total_slices) * 100
                    st.markdown(
                        f"""
                        <div class="nr-tile" style="margin-bottom:0.55rem;">
                          <div class="nr-flex-between" style="font-size:0.84rem;">
                            <strong style="color:#fff;">{cls}</strong>
                            <span style="color:#d4d4d8;font-variant-numeric:tabular-nums;">{pc[cls]['n_query']:,} slice · {pc[cls]['n_patients']} pasien ({share:.1f}%)</span>
                          </div>
                          <div class="nr-prob-track" style="margin-top:0.45rem;height:7px;">
                            <div class="nr-prob-fill" style="width:{share:.1f}%;"></div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        with c2:
            with st.container(border=True):
                st.markdown('<span class="nr-section-title">Confusion Matrix Top-10 Retrieval (%) &amp; Dampak Ukuran Tumor</span>', unsafe_allow_html=True)
                conf_df = pd.DataFrame(summary["topk_confusion_pct"]).T
                st.dataframe(conf_df, use_container_width=True)
                sc = st.columns(3, gap="small")
                for col_b, cls in zip(sc, ["Meningioma", "Glioma", "Pituitary"]):
                    p_cls = pc[cls]
                    col_b.markdown(
                        f"""
                        <div class="nr-tile" style="font-size:0.75rem;font-variant-numeric:tabular-nums;">
                          <div style="font-weight:700;color:#fff;margin-bottom:0.25rem;">{cls}</div>
                          <div style="color:#d4d4d8;">AP Kecil: <strong style="color:#fff;">{p_cls['ap_by_size']['Kecil']*100:.1f}%</strong></div>
                          <div style="color:#d4d4d8;">AP Sedang: <strong style="color:#fff;">{p_cls['ap_by_size']['Sedang']*100:.1f}%</strong></div>
                          <div style="color:#d4d4d8;">AP Besar: <strong style="color:#93c5fd;">{p_cls['ap_by_size']['Besar']*100:.1f}%</strong></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with sub_charts:
        for i in range(0, len(CHART_ITEMS), 2):
            c_left, c_right = st.columns(2, gap="medium")
            for col_box, (fname, cat, title, desc) in zip([c_left, c_right], CHART_ITEMS[i : i + 2]):
                p = EVAL_DIR / fname
                if p.exists():
                    uri = b64_img_uri(read_file_bytes(str(p)), "image/png")
                    with col_box:
                        with st.container(border=True):
                            st.markdown(
                                f"""
                                <div style="margin-bottom:0.55rem;">
                                  <span class="nr-badge-blue">{cat}</span>
                                  <div style="font-size:0.9rem;font-weight:600;color:#fff;margin-top:0.35rem;">{title}</div>
                                </div>
                                <img src="{uri}" alt="{title}" class="nr-chart-img" />
                                <p style="font-size:0.76rem;color:#a1a1aa;margin:0.55rem 0 0 0;line-height:1.45;">{desc}</p>
                                """,
                                unsafe_allow_html=True,
                            )


def render_about_tab() -> None:
    # Hero Bento Card matching HF AboutView.tsx including published Code Ocean DOI
    st.markdown(
        """
        <div class="nr-surface" style="margin-bottom:1rem;">
          <span class="nr-badge-blue">Final Project · Mata Kuliah Temu Kembali Citra</span>
          <h2 style="margin:0.65rem 0 0.45rem 0;font-size:1.65rem;font-weight:700;color:#fff;letter-spacing:-0.025em;">
            NeuroRetrieve — Content-Based Medical Image Retrieval (CBMIR) Tumor Otak CE-MRI
          </h2>
          <p style="margin:0;max-width:860px;font-size:0.88rem;line-height:1.6;color:#d4d4d8;">
            Sistem temu kembali citra medis berbasis konten untuk mengidentifikasi kemiripan citra T1-weighted
            Contrast-Enhanced MRI (CE-MRI) pada tiga kelas tumor otak (Meningioma, Glioma, Pituitary) menggunakan
            representasi fitur CNN pretrained, cosine similarity, dan Rocchio Relevance Feedback.
          </p>
          <div style="display:flex;flex-wrap:wrap;gap:0.6rem;margin-top:1.1rem;">
            <a class="nr-link-btn nr-link-btn-blue" href="https://doi.org/10.24433/CO.9065907.v1" target="_blank" rel="noopener noreferrer">
              Code Ocean (DOI: 10.24433/CO.9065907.v1)
            </a>
            <a class="nr-link-btn" href="https://doi.org/10.6084/m9.figshare.1512427.v5" target="_blank" rel="noopener noreferrer">
              Dataset Figshare CE-MRI (DOI)
            </a>
            <a class="nr-link-btn" href="https://github.com/kebabresing/CBMIR-Tumor-Otak" target="_blank" rel="noopener noreferrer">
              GitHub Repository
            </a>
            <a class="nr-link-btn" href="https://rt5080s-neuroretrieve.static.hf.space/" target="_blank" rel="noopener noreferrer">
              Versi Hugging Face (45 Model)
            </a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.0, 1.35], gap="medium")
    with c1:
        st.markdown(
            """
            <div class="nr-surface">
              <div class="nr-section-title">Tim Pengembang &amp; Dosen Pembimbing</div>
              <div class="nr-tile" style="margin-bottom:0.65rem;">
                <div style="font-size:0.74rem;color:#a1a1aa;">Penulis 1</div>
                <div style="font-size:0.92rem;font-weight:600;color:#fff;">Akhmad Zamri Ardani</div>
                <div style="font-size:0.75rem;color:#93c5fd;font-variant-numeric:tabular-nums;">NIM 202310370311406</div>
              </div>
              <div class="nr-tile" style="margin-bottom:0.65rem;">
                <div style="font-size:0.74rem;color:#a1a1aa;">Penulis 2</div>
                <div style="font-size:0.92rem;font-weight:600;color:#fff;">Muchammad Rifqi Dzaki Arrafi</div>
                <div style="font-size:0.75rem;color:#93c5fd;font-variant-numeric:tabular-nums;">NIM 202310370311441</div>
              </div>
              <div class="nr-tile">
                <div style="font-size:0.74rem;color:#a1a1aa;">Dosen Pengampu / Pembimbing</div>
                <div style="font-size:0.92rem;font-weight:600;color:#fff;">Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM.</div>
                <div style="font-size:0.75rem;color:#a1a1aa;">Program Studi Informatika · Universitas Muhammadiyah Malang</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="nr-surface">
              <div class="nr-section-title">Arsitektur &amp; Protokol Evaluasi</div>
              <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0.65rem;">
                <div class="nr-tile">
                  <div style="font-size:0.76rem;font-weight:600;color:#93c5fd;">3 Arsitektur CNN Pretrained</div>
                  <p style="font-size:0.76rem;line-height:1.5;color:#d4d4d8;margin:0.35rem 0 0 0;">
                    ResNet50 (2048-D), EfficientNet-B0 (1280-D), dan DenseNet121 (1024-D) dilatih menggunakan 5-fold
                    patient-level GroupKFold tanpa kebocoran pasien antara galeri dan query uji.
                  </p>
                </div>
                <div class="nr-tile">
                  <div style="font-size:0.76rem;font-weight:600;color:#93c5fd;">3 Skenario Eksperimen</div>
                  <p style="font-size:0.76rem;line-height:1.5;color:#d4d4d8;margin:0.35rem 0 0 0;">
                    Skenario 1 (Original), Skenario 2 (Augmentation), dan Skenario 3 (Percentile Clipping + Otsu ROI Crop +
                    CLAHE + Augmentation). Total 45 model terlatih terarsip pada DOI Code Ocean.
                  </p>
                </div>
                <div class="nr-tile">
                  <div style="font-size:0.76rem;font-weight:600;color:#93c5fd;">Cosine Similarity &amp; Rocchio RF</div>
                  <p style="font-size:0.76rem;line-height:1.5;color:#d4d4d8;margin:0.35rem 0 0 0;">
                    Vektor fitur L2-normalized dibandingkan dengan dot-product cosine similarity, lalu diperbarui secara
                    interaktif dengan rumus Rocchio: q′ = α·q₀ + β·μ(R⁺) − γ·μ(R⁻).
                  </p>
                </div>
                <div class="nr-tile">
                  <div style="font-size:0.76rem;font-weight:600;color:#93c5fd;">Runtime Versi Streamlit</div>
                  <p style="font-size:0.76rem;line-height:1.5;color:#d4d4d8;margin:0.35rem 0 0 0;font-variant-numeric:tabular-nums;">
                    ONNX Runtime CPU (<code>resnet50_aug_fold1</code>, <code>efficientnet_b0_orig_fold1</code>) ·
                    2.451 vektor galeri Fold 1 · 3.064 slice Figshare (CC BY 4.0).
                  </p>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_welcome_page(ev: dict) -> None:
    render_header()
    overall = ev["summary"]["overall"]
    marquee_text = (
        "Final Project Temu Kembali Citra · CBMIR Tumor Otak CE-MRI · "
        "Akhmad Zamri Ardani (202310370311406) &amp; Muchammad Rifqi Dzaki Arrafi (202310370311441) · Informatika UMM"
    )

    hero_html = (
        '<div class="nr-welcome-hero">'
        '<div class="nr-marquee-wrap">'
        f'<div class="nr-marquee-track"><span style="padding:0 1rem;white-space:nowrap;">{marquee_text}</span>'
        f'<span style="padding:0 1rem;white-space:nowrap;" aria-hidden="true">{marquee_text}</span></div>'
        '</div>'
        '<h1 class="nr-welcome-title">NeuroRetrieve</h1>'
        '<div class="nr-welcome-sub">'
        'Brain Tumor CE-MRI Retrieval &amp; Rocchio Relevance Feedback. Temu kembali citra MRI otak '
        'berbasis vektor fitur CNN terlatih, cosine similarity, dan pemeringkatan ulang interaktif berbasis umpan balik relevan.'
        '</div>'
        '<div class="nr-cta-row">'
        '<a class="nr-cta-white" href="https://rt5080s-neuroretrieve.static.hf.space/" target="_blank" rel="noopener noreferrer">'
        'Advanced Dashboard (Hugging Face) &rarr;'
        '</a>'
        '<a class="nr-cta-clear" href="?page=workspace" target="_self">'
        'Mulai di Streamlit'
        '</a>'
        '</div>'
        '<div style="max-width:940px;margin:1.15rem auto 0 auto;display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:0.75rem;text-align:left;">'
        '<div class="nr-tile" style="padding:0.8rem 1rem;">'
        '<div style="font-size:0.76rem;font-weight:600;color:#93c5fd;">Advanced Dashboard · Hugging Face</div>'
        '<div style="font-size:0.75rem;color:#d4d4d8;margin-top:0.25rem;line-height:1.45;">'
        '<strong>45 model lengkap</strong> (5-fold × 3 skenario × 3 CNN), 30 sampel uji terindeks, UI Liquid Glass, dan online 24/7 tanpa <em>sleep</em>.'
        '</div></div>'
        '<div class="nr-tile" style="padding:0.8rem 1rem;">'
        '<div style="font-size:0.76rem;font-weight:600;color:#e4e4e7;">Versi Streamlit · ONNX CPU</div>'
        '<div style="font-size:0.75rem;color:#d4d4d8;margin-top:0.25rem;line-height:1.45;">'
        '<strong>2 model terbaik Fold 1</strong> (karena batas RAM ~1 GB Streamlit Cloud), mendukung <strong>upload MRI bebas</strong> (.png/.jpg/.mat) ke 2.451 galeri.'
        '</div></div>'
        '</div>'
        '<div class="nr-welcome-kpis">'
        '<div class="nr-kpi-card" style="text-align:left;">'
        '<div class="nr-kpi-label">mAP Terbaik (Tanpa RF)</div>'
        '<div class="nr-kpi-val" style="color:#60a5fa;">90.11%</div>'
        '<div class="nr-kpi-sub">Augmentation + ResNet50 · 5-Fold CV</div>'
        '</div>'
        '<div class="nr-kpi-card" style="text-align:left;">'
        '<div class="nr-kpi-label">mAP + Rocchio RF Tertinggi</div>'
        '<div class="nr-kpi-val" style="color:#7dd3fc;">94.30%</div>'
        '<div class="nr-kpi-sub">Original + EfficientNet-B0 · P@10 90.67%</div>'
        '</div>'
        '<div class="nr-kpi-card" style="text-align:left;">'
        '<div class="nr-kpi-label">Dataset Figshare CE-MRI</div>'
        '<div class="nr-kpi-val" style="color:#ffffff;">3,064</div>'
        f'<div class="nr-kpi-sub">233 pasien · Cls Acc {overall["cls_acc"]*100:.2f}%</div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_html=True)

    footer_html = (
        '<div class="nr-welcome-footer">'
        '<span>3 Kelas Target Tumor Otak T1-weighted CE-MRI · '
        '<a href="https://doi.org/10.24433/CO.9065907.v1" target="_blank" rel="noopener noreferrer" style="color:#93c5fd;text-decoration:none;">'
        'Code Ocean DOI: 10.24433/CO.9065907.v1</a></span>'
        '<div style="display:flex;gap:0.45rem;flex-wrap:wrap;">'
        '<span class="nr-badge-blue">Meningioma</span>'
        '<span class="nr-badge-neutral">Glioma</span>'
        '<span class="nr-badge-neutral">Pituitary</span>'
        '</div></div>'
    )
    st.markdown(footer_html, unsafe_allow_html=True)


def main() -> None:
    class_names = load_class_labels()
    samples = load_samples()
    eval_assets = load_eval_assets()

    qp = st.query_params.get("page")
    if qp == "workspace":
        st.session_state["nr_page"] = "workspace"
    elif "nr_page" not in st.session_state:
        st.session_state["nr_page"] = "welcome"

    if st.session_state["nr_page"] == "welcome":
        render_welcome_page(eval_assets)
        return

    render_header()
    c_back, _ = st.columns([1.2, 8.8])
    with c_back:
        if st.button("← Welcome", key="back_to_welcome", use_container_width=True):
            st.session_state["nr_page"] = "welcome"
            st.query_params.clear()
            st.rerun()

    tab_ret, tab_eval, tab_about = st.tabs(
        ["Pencarian & Rocchio RF", "Evaluasi & Error Analysis", "Tentang Proyek"]
    )
    with tab_ret:
        render_retrieval_tab(class_names, samples)
    with tab_eval:
        render_analytics_tab(eval_assets)
    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
