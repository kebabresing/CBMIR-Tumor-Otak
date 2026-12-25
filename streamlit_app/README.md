# NeuroRetrieve — Versi Standalone Streamlit

Versi mandiri **NeuroRetrieve** (CBMIR Tumor Otak CE-MRI + Rocchio Relevance Feedback) berbasis **Streamlit + ONNX Runtime CPU**, dipisahkan di folder `streamlit_app/` agar mudah dijalankan di Streamlit Community Cloud maupun dihapus tanpa menyentuh proyek utama.

## Menjalankan Secara Lokal

```powershell
streamlit run streamlit_app/app.py
```

Atau klik dua kali `streamlit_app/start_streamlit.bat`.

## Deploy ke Streamlit Community Cloud

1. Pastikan folder `streamlit_app/` ikut ter-push ke GitHub.
2. Buka https://share.streamlit.io -> **New app**.
3. Pilih repositori `kebabresing/CBMIR-Tumor-Otak`, branch `main`, dan isi **Main file path**:
   ```text
   streamlit_app/app.py
   ```
4. Klik **Deploy**. Dependencies akan dibaca otomatis dari `streamlit_app/requirements.txt` (tanpa PyTorch, ringan di RAM < 1 GB).

## Menghapus Versi Ini

Cukup hapus seluruh folder `streamlit_app/` — tidak ada file lain di proyek yang diubah oleh modul ini.
