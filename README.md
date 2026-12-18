# Content-Based Medical Image Retrieval (CBMIR) Tumor Otak pada CE-MRI

Proyek Final Project Mata Kuliah **Temu Kembali Citra** — Program Studi Informatika, Fakultas Teknik, Universitas Muhammadiyah Malang (2026).

**Penulis:**
- Akhmad Zamri Ardani (202310370311406)
- Muchammad Rifqi Dzaki Arrafi (202310370311441)
- Pembimbing / Dosen Pengampu: Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM., SMIEEE

---

## Ringkasan Proyek

Sistem *Content-Based Medical Image Retrieval* (CBMIR) untuk citra **T1-weighted Contrast-Enhanced MRI (CE-MRI)** tumor otak (dataset Figshare Cheng dkk.: 3.064 irisan, 233 pasien, 3 kelas: *Meningioma*, *Glioma*, *Pituitary*) menggunakan:
- **Ekstraksi fitur:** Fine-tuning arsitektur pra-latih ImageNet (**EfficientNet-B0**, **ResNet50**, **DenseNet121**) dengan *Global Average Pooling* (GAP) + normalisasi L2.
- **Pencarian:** Kemiripan kosinus (*cosine similarity*).
- **Perbaikan peringkat:** *Relevance Feedback* berbasis **Rocchio** dengan tuning parameter pada *validation split* berbasis pasien.
- **Protokol evaluasi bebas kebocoran:** Pemeriksaan duplikat *perceptual hashing* (pHash) + *5-fold GroupKFold* berbasis pasien.

### Hasil Utama (5-Fold CV Berbasis Pasien — Google Colab H100)

| Konfigurasi Terbaik | P@5 (%) | P@10 (%) | mAP (%) | mAP + Rocchio RF (%) | Waktu Kueri |
|---|---:|---:|---:|---:|---:|
| **ResNet50 (Skenario Augmentation)** *(mAP terbaik)* | 90,49 ± 0,81 | 90,49 ± 0,81 | **90,11 ± 1,65** | 93,17 ± 1,27 | 0,033 ms |
| **EfficientNet-B0 (Skenario Original)** *(P@10 & +RF terbaik)* | **90,81 ± 1,13** | **90,67 ± 1,05** | 89,93 ± 1,86 | **94,30 ± 1,85** | 0,033 ms |

---

## Struktur Direktori

- `CBMIR_Tumor_Otak.ipynb` — Notebook Jupyter standar (kompatibel dengan JupyterLab, VS Code, dan Google Colab T4/L4/H100) yang menggabungkan eksperimen utama (45 pelatihan + ekspor 45 model `.pth` fp16) dan *error analysis* empiris dalam satu alur kerja interaktif.
- `codeocean_capsule/` — Paket Compute Capsule siap unggah ke **Code Ocean** (`code/`, `data/`, `environment/`, `results/`) sesuai standar kurasi DOI.
- `scripts/` — Skrip Python sumber (`notebook.py` untuk Marimo, `error_analysis.py` untuk diagnostik *error analysis*).
- `results/` — Rekap hasil eksperimen utama (`full_results.csv`, `table3_results.csv`, `table4_per_class.csv`, `table5_sota.csv`, 4 grafik `.png`) dan subfolder `error_analysis/`.
- `docs/` — Dokumen akademik (`LAPORAN FINAL CBMIRv3.docx`, `Artikel_CBMIR_Tumor_Otak.docx`, `Proposal_Final_Project_CBMIR_Tumor_Otak.docx`, `Template Laporan Final Project.docx`).
- `brain_tumor_data/` — Dataset Figshare CE-MRI (`brainTumorDataPublic.zip` + 3.065 file `.mat`).
- `requirements.txt` — Daftar dependensi Python.

---

## Cara Menjalankan

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```
*(Disarankan menggunakan PyTorch versi CUDA jika menjalankan di GPU NVIDIA.)*

### 2. Menjalankan Lewat Jupyter Notebook (Disarankan)
Buka `CBMIR_Tumor_Otak.ipynb` di **VS Code**, **JupyterLab**, atau **Google Colab**, lalu jalankan cell secara berurutan (Bagian 1 untuk eksperimen utama dan Bagian 2 untuk *error analysis*).

Atau melalui terminal:
```bash
jupyter lab CBMIR_Tumor_Otak.ipynb
```

### 3. Menjalankan Eksperimen Utama (Notebook Marimo)
```bash
marimo run scripts/notebook.py
```
Dataset Figshare CE-MRI (3.064 irisan) akan diunduh dan diekstrak secara otomatis ke folder `brain_tumor_data/` jika belum tersedia.

### 4. Menjalankan Error Analysis (Skrip Standalone)
```bash
python scripts/error_analysis.py
```
Seluruh output analisis dan grafik akan disimpan ke folder `results/error_analysis/`.

### 5. Reproducibility & Publish di Code Ocean
1. Jalankan `CBMIR_Tumor_Otak.ipynb` (mis. di Google Colab H100) untuk menghasilkan 45 bobot model `.pth` (fp16) di `CBMIR_Results/saved_models/`.
2. Upload isi `codeocean_capsule/code/` (`train.py`, `test.py`, `run`, `README.md`) ke `/code` Code Ocean dan `codeocean_capsule/environment/` (`Dockerfile`, `requirements.txt`) ke `/environment`.
3. Upload `class_labels.json`, `brainTumorDataPublic.zip` (ke `/data/testing_dataset/`), dan seluruh 45 file `.pth` (ke `/data/saved_models/`).
4. Jalankan **Reproducible Run**, pastikan `/results/` terisi lengkap (`evaluation_metrics.txt`, `classification_report.csv`, `confusion_matrix.png`, dll.), lalu klik **Publish** untuk verifikasi kurator hingga DOI terbit. Panduan lengkap tersedia di `codeocean_capsule/code/README.md`.
