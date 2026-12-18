# Code Ocean Compute Capsule Environment — CBMIR Brain Tumor (CE-MRI)
# Self-contained Dockerfile (no external COPY required; compatible with Code Ocean starter PyTorch image)
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir \
    "numpy>=1.26.0" \
    "pandas>=2.1.0" \
    "scipy>=1.11.0" \
    "scikit-learn>=1.4.0" \
    "opencv-python-headless>=4.9.0" \
    "h5py>=3.10.0" \
    "Pillow>=10.2.0" \
    "imagehash==4.3.2" \
    "matplotlib>=3.8.0" \
    "seaborn>=0.13.0"
