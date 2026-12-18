# 🏡 CaliEstate Analytics — Prediksi Harga Rumah California (UAS Machine Learning)

Aplikasi web interaktif berbasis **Streamlit** dan **Plotly** untuk melakukan Exploratory Data Analysis (EDA), Feature Engineering, komparasi 4 algoritma Machine Learning regresi, evaluasi metrik lengkap, hingga simulasi prediksi harga properti secara *real-time* menggunakan dataset **California Housing (`housing.csv`)**.

## ✨ Fitur Utama
1. **Eksplorasi & Peta Geospasial (EDA)**
   - Filter dinamis di sidebar (kategori kedekatan laut, rentang harga, rentang usia bangunan).
   - Peta sebaran harga rumah California interaktif berbasis MapLibre (`carto-darkmatter`).
   - Histogram + Boxplot interaktif, Violin Plot per wilayah, Heatmap Korelasi (Pearson/Spearman), serta tabel audit skema dan deteksi outlier (IQR).
2. **Preprocessing & Rekayasa Fitur**
   - Penanganan 207 nilai kosong pada `total_bedrooms` menggunakan `SimpleImputer(strategy="median")` di dalam `Pipeline` (anti *data leakage*).
   - Rekayasa 3 fitur rasio properti: `rooms_per_household`, `bedrooms_per_room`, dan `population_per_household`.
   - `Stratified Split` berbasis distribusi `median_income`, `StandardScaler`, dan `OneHotEncoder`.
3. **Pemodelan & Evaluasi Metrik**
   - Perbandingan 4 algoritma regresi: **HistGradientBoosting Regressor**, **Extra Trees Regressor**, **K-Nearest Neighbors (KNN)**, dan **Ridge Regression (L2)**.
   - Metrik evaluasi lengkap: **R² Score**, **RMSE**, **MAE**, dan **MAPE (%)**.
   - Diagnostik visual interaktif: Actual vs Predicted, Distribusi Residual, dan Permutation Feature Importance.
4. **Kalkulator Estimasi & Simulasi What-If**
   - 5 Preset kawasan ikonik California (San Francisco Bay, Los Angeles Metro, San Diego Coastal, Sacramento Inland, Silicon Valley).
   - Estimasi harga beserta rentang kepercayaan (±1 MAE), segmen harga, peta pin lokasi, dan kurva sensitivitas pendapatan (*What-If Analysis*).

## 🚀 Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Cara Deploy Gratis ke Streamlit Community Cloud (Syarat UAS)
1. Buat repository baru di **GitHub** (misalnya `caliestate-housing-uas`).
2. Upload seluruh file proyek ini (`app.py`, `requirements.txt`, `.streamlit/config.toml`, `data/housing.csv`, `src/`, `README.md`) ke repository GitHub tersebut.
3. Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun GitHub.
4. Klik **Create app** → pilih repository Anda → branch `main` → Main file path: `app.py` → klik **Deploy**.
5. Setelah live, salin URL `https://<nama-app>.streamlit.app/` untuk dikumpulkan sesuai format jawaban UAS.

## 📝 Format Jawaban UAS
```text
NAMA        : SEAN RAAF RAMADHAN
NIM         : 241011401695
KODE KELAS  : 05TPLK004
DATASET     : CALIFORNIA HOUSING DATASET

California Housing Streamlit Link : https://<nama-app>.streamlit.app/
```
