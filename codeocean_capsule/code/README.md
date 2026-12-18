# Content-Based Medical Image Retrieval (CBMIR) for Brain Tumors on CE-MRI

This Compute Capsule provides **100% offline reproducible evaluation** for deep-learning-based Content-Based Medical Image Retrieval (CBMIR) on T1-weighted Contrast-Enhanced MRI (CE-MRI) brain tumor slices across three tumor classes (*Meningioma*, *Glioma*, and *Pituitary*).

## Reproducibility Protocol & Scope

- **Training Environment:** All 45 fold models (3 preprocessing/augmentation scenarios × 3 pretrained CNN backbones × 5 patient-level folds) were trained on Google Colab (**NVIDIA H100 80 GB VRAM**) using `CBMIR_Tumor_Otak.ipynb` (equivalent standalone script: `code/train.py`, optional to run).
- **Offline Reproducible Testing (`code/run` → `code/test.py`):** During Code Ocean *Reproducible Run*, internet access is disabled. `test.py` operates 100% offline:
  - Reads `/data` strictly read-only (extracting `.zip` archives into `/tmp` if needed).
  - Initializes `EfficientNet-B0`, `ResNet50`, and `DenseNet121` with `weights=None` (no remote ImageNet downloads) and loads all 45 half-precision (`fp16`) checkpoints from `/data/saved_models/` (cast safely to `fp32` for both GPU and CPU execution).
  - Reproduces all retrieval metrics (`P@5`, `P@10`, `P@20`, `R@10`, `F1@10`, `mAP`, `mAP + Rocchio RF`, query latency), SOTA comparison, visualizations, and full error analysis of the winning configuration (`Augmentation + ResNet50`).

## Capsule Structure

```text
Compute Capsule/
├── code/
│   ├── train.py          # Optional standalone training script (trained weights already supplied in /data)
│   ├── test.py           # Main offline evaluation script (executed by `run`)
│   ├── run               # Code Ocean entrypoint (Unix LF)
│   └── README.md         # This documentation
├── data/
│   ├── saved_models/     # 45 trained fp16 PyTorch checkpoints (Model_Skenario*_fold*.pth, ~999 MB)
│   ├── testing_dataset/  # Figshare CE-MRI dataset (brainTumorDataPublic.zip or extracted .mat files, ~839 MB)
│   ├── class_labels.json # Class index mapping (1: Meningioma, 2: Glioma, 3: Pituitary)
│   └── fold_splits.json  # Fixed 5-fold patient-level test & validation splits (ensures identical leakage-free evaluation across scikit-learn versions)
├── environment/
│   ├── Dockerfile        # Self-contained PyTorch + headless pip environment
│   └── requirements.txt  # Python dependencies reference
└── results/              # Populated automatically by `Reproducible Run`
```

## Dataset Citation & License

- **Dataset:** Figshare Brain Tumor Dataset (T1-weighted CE-MRI, 3,064 slices from 233 patients)
- **Author & Citation:** Jun Cheng (2017), *Brain Tumor Dataset*, Figshare, Version 5. DOI: `10.6084/m9.figshare.1512427.v5`
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)

## Expected Runtime & Compute

- **Total `/data` size:** ~1.84 GB (`45` `.pth` checkpoints + `brainTumorDataPublic.zip`)
- **Estimated runtime for `Reproducible Run`:** ~2.5–3 minutes on GPU (e.g., T4/A10/H100), or ~15–20 minutes on CPU.

## Expected Outputs in `/results/`

- `evaluation_metrics.txt` — Summary report of all 9 configurations, best configuration, and per-class metrics
- `classification_report.csv` — Per-class retrieval & classification precision/recall report for the best model
- `confusion_matrix.png` — Top-10 retrieval composition & classification confusion matrix
- `table3_results.csv`, `table4_per_class.csv`, `table5_sota.csv`, `full_results.csv` — Complete benchmark tables
- `sample_images.png`, `mAP_comparison.png`, `mAP_vs_RF.png`, `metrics_heatmap.png` — Main evaluation figures
- `error_analysis/` — `summary.json`, `per_query_results.csv`, `fold_summary.csv`, `training_history.csv`, and 6 diagnostic figures (`fig_confusion.png`, `fig_ap_distribution.png`, `fig_ap_vs_tumor_size.png`, `fig_retrieval_examples.png`, `fig_tsne.png`, `fig_training_curves.png`)

---

## Panduan Ringkas Upload & Publish (Bahasa Indonesia)

1. **Environment:** Gunakan `environment/Dockerfile` atau pilih starter environment **PyTorch** dan pasang paket di `environment/requirements.txt` melalui *Environment → pip*.
2. **Code (`/code`):** Upload `train.py`, `test.py`, `run`, dan `README.md`, lalu klik kanan `run` → **Set as file to run**.
3. **Data (`/data`):** Upload `class_labels.json` dan `fold_splits.json` ke `/data/`, `brainTumorDataPublic.zip` ke `/data/testing_dataset/`, dan seluruh 45 file `.pth` dari `codeocean_capsule/data/saved_models/` ke `/data/saved_models/`.
4. **Publish:** Klik **Reproducible Run**, pastikan seluruh hasil di `/results` terisi tanpa error, lalu klik **Publish** untuk verifikasi kurator hingga **DOI** terbit.
