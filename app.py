from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_utils import (
    CALIFORNIA_PRESETS,
    ENGINEERED_COLS,
    NUMERIC_BASE_COLS,
    OCEAN_LABELS_ID,
    TARGET_COL,
    add_engineered_features,
    classify_price_tier,
    get_iqr_outlier_summary,
    get_schema_audit,
    load_raw_data,
)
from src.modeling import (
    MODEL_CATALOG,
    compute_permutation_importance,
    train_and_evaluate_all,
)

# ---------------------------------------------------------------------------
# Page Config & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CaliEstate Analytics | Prediksi Harga Rumah California",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #132A3E 55%, #0D3B3E 100%);
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(20, 184, 166, 0.16);
        color: #5EEAD4;
        border: 1px solid rgba(94, 234, 212, 0.35);
        border-radius: 999px;
        padding: 0.2rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.2;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.98rem;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: #131C31;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #5EEAD4;
        margin-top: 0.35rem;
    }
    .result-box {
        background: linear-gradient(145deg, #131C31 0%, #0F2933 100%);
        border: 1px solid rgba(20, 184, 166, 0.45);
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
    }
    .tier-pill {
        display: inline-block;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-top: 0.4rem;
    }
    .section-note {
        background: rgba(19, 28, 49, 0.85);
        border-left: 4px solid #14B8A6;
        padding: 0.8rem 1rem;
        border-radius: 0 10px 10px 0;
        color: #CBD5E1;
        font-size: 0.9rem;
        margin: 0.75rem 0 1rem 0;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-size: 0.95rem;
        font-weight: 600;
        padding: 0.65rem 1.1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(19,28,49,0.55)",
    font=dict(color="#E2E8F0"),
    margin=dict(l=20, r=20, t=48, b=20),
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_raw_data()


@st.cache_resource(show_spinner="Melatih 4 model regresi dan menghitung metrik evaluasi...")
def get_trained_models(
    test_size: float,
    use_engineered: bool,
    hgb_max_iter: int,
    et_estimators: int,
    knn_k: int,
    ridge_alpha: float,
):
    raw_df = get_dataset()
    return train_and_evaluate_all(
        raw_df=raw_df,
        test_size=test_size,
        use_engineered=use_engineered,
        hgb_max_iter=hgb_max_iter,
        et_estimators=et_estimators,
        knn_k=knn_k,
        ridge_alpha=ridge_alpha,
    )


@st.cache_data(show_spinner=False)
def get_perm_importance(
    model_key: str,
    test_size: float,
    use_engineered: bool,
    hgb_max_iter: int,
    et_estimators: int,
    knn_k: int,
    ridge_alpha: float,
) -> pd.DataFrame:
    results, _, X_test, y_test = get_trained_models(
        test_size, use_engineered, hgb_max_iter, et_estimators, knn_k, ridge_alpha
    )
    return compute_permutation_importance(results[model_key].pipeline, X_test, y_test)


def render_kpi_card(label: str, value: str, sub: str, accent: str = "#5EEAD4") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub" style="color: {accent};">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_geo_map(df_plot: pd.DataFrame, zoom: float = 4.6, center: dict | None = None, title: str = ""):
    center_coords = center or {"lat": 36.75, "lon": -119.42}
    fig = px.scatter_map(
        df_plot,
        lat="latitude",
        lon="longitude",
        color="median_house_value",
        size="population",
        size_max=18,
        color_continuous_scale="Turbo",
        hover_name="ocean_proximity",
        hover_data={
            "median_house_value": ":$,.0f",
            "median_income": ":.2f",
            "housing_median_age": ":.0f",
            "population": ":,.0f",
            "latitude": ":.2f",
            "longitude": ":.2f",
        },
        zoom=zoom,
        center=center_coords,
        map_style="carto-darkmatter",
        title=title,
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"),
        margin=dict(l=0, r=0, t=42 if title else 8, b=0),
        coloraxis_colorbar=dict(title="Harga (USD)", tickprefix="$"),
        height=490,
    )
    return fig


# ---------------------------------------------------------------------------
# Load Data & Sidebar Controls
# ---------------------------------------------------------------------------
raw_df = get_dataset()
all_ocean = sorted(raw_df["ocean_proximity"].dropna().unique().tolist())

with st.sidebar:
    st.markdown("### 🏡 CaliEstate Studio")
    st.caption("Dashboard Interaktif UAS Machine Learning — California Housing")
    st.divider()

    st.markdown("#### 🔍 Filter Eksplorasi (EDA)")
    selected_ocean = st.multiselect(
        "Kedekatan dengan Laut",
        options=all_ocean,
        default=all_ocean,
        format_func=lambda x: f"{x} ({OCEAN_LABELS_ID.get(x, x)})",
    )
    price_min, price_max = int(raw_df[TARGET_COL].min()), int(raw_df[TARGET_COL].max())
    price_range = st.slider(
        "Rentang Harga Rumah (USD)",
        min_value=price_min,
        max_value=price_max,
        value=(price_min, price_max),
        step=5000,
        format="$%d",
    )
    age_range = st.slider(
        "Rentang Usia Bangunan (Tahun)",
        min_value=int(raw_df["housing_median_age"].min()),
        max_value=int(raw_df["housing_median_age"].max()),
        value=(int(raw_df["housing_median_age"].min()), int(raw_df["housing_median_age"].max())),
    )

    st.divider()
    st.markdown("#### ⚙️ Konfigurasi Pemodelan")
    test_pct = st.slider("Proporsi Data Uji (%)", min_value=10, max_value=35, value=20, step=5)
    use_engineered = st.toggle("Aktifkan Feature Engineering", value=True)

    with st.expander("Tuning Hyperparameter Model", expanded=False):
        hgb_max_iter = st.slider("HistGB: max_iter", 100, 350, 220, step=20)
        et_estimators = st.slider("ExtraTrees: n_estimators", 40, 150, 80, step=10)
        knn_k = st.slider("KNN: jumlah tetangga (k)", 3, 25, 11, step=2)
        ridge_alpha = st.select_slider("Ridge: alpha (L2)", options=[0.1, 1.0, 5.0, 10.0, 50.0, 100.0], value=10.0)

    st.divider()
    mhs_nama = "Sean Raaf Ramadhan"
    mhs_nim = "241011401695"
    mhs_kelas = "05TPLK004"
    st.markdown(
        f"""
        <div style="background:#0F172A; border:1px solid rgba(20,184,166,0.3); border-radius:12px; padding:0.9rem 1rem;">
            <div style="font-size:0.75rem; color:#5EEAD4; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; margin-bottom:0.45rem;">
                👤 Disusun Oleh
            </div>
            <div style="font-size:0.95rem; font-weight:700; color:#F8FAFC; margin-bottom:0.2rem;">{mhs_nama}</div>
            <div style="font-size:0.83rem; color:#CBD5E1;">NIM: <strong>{mhs_nim}</strong></div>
            <div style="font-size:0.83rem; color:#CBD5E1;">Kelas: <strong>{mhs_kelas}</strong></div>
            <div style="font-size:0.78rem; color:#94A3B8; margin-top:0.4rem;">Dataset: California Housing ({len(raw_df):,} baris)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Apply EDA filter
filtered_df = raw_df[
    raw_df["ocean_proximity"].isin(selected_ocean if selected_ocean else all_ocean)
    & raw_df[TARGET_COL].between(price_range[0], price_range[1])
    & raw_df["housing_median_age"].between(age_range[0], age_range[1])
].copy()

if filtered_df.empty:
    st.warning("Kombinasi filter saat ini menghasilkan 0 baris. Menampilkan seluruh dataset.")
    filtered_df = raw_df.copy()

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">UAS MACHINE LEARNING • STREAMLIT CLOUD READY</div>
        <h1 class="hero-title">CaliEstate Analytics: Eksplorasi & Prediksi Harga Properti California</h1>
        <p class="hero-sub">
            Analisis geospasial interaktif, rekayasa fitur properti, komparasi 4 algoritma regresi
            (HistGradientBoosting, Extra Trees, KNN, Ridge), serta simulasi estimasi harga What-If.
            <br><span style="color:#94A3B8; font-size:0.86rem;">Disusun oleh: <strong style="color:#F8FAFC;">{mhs_nama}</strong> ({mhs_nim}) • Kelas {mhs_kelas}</span>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_eda, tab_prep, tab_model, tab_sim = st.tabs(
    [
        "🗺️ Eksplorasi & Peta Geospasial (EDA)",
        "🧪 Preprocessing & Rekayasa Fitur",
        "📈 Pemodelan & Evaluasi Metrik",
        "🎯 Kalkulator Estimasi & Simulasi What-If",
    ]
)

# ===========================================================================
# TAB 1: EDA & GEOSPATIAL
# ===========================================================================
with tab_eda:
    capped_count = int((filtered_df[TARGET_COL] >= 500_000).sum())
    capped_pct = (capped_count / len(filtered_df)) * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Blok Hunian",
            f"{len(filtered_df):,}",
            f"Dari {len(raw_df):,} total baris ({len(filtered_df)/len(raw_df)*100:.1f}%)",
        )
    with c2:
        render_kpi_card(
            "Median Harga Rumah",
            f"${filtered_df[TARGET_COL].median():,.0f}",
            f"Rata-rata: ${filtered_df[TARGET_COL].mean():,.0f}",
            accent="#38BDF8",
        )
    with c3:
        render_kpi_card(
            "Median Pendapatan",
            f"${filtered_df['median_income'].median() * 10_000:,.0f}/thn",
            f"Skala dataset: {filtered_df['median_income'].median():.2f} (x $10k)",
            accent="#F59E0B",
        )
    with c4:
        render_kpi_card(
            "Data Terbatas ($500k Cap)",
            f"{capped_count:,} blok",
            f"{capped_pct:.2f}% blok mencapai batas atas sensus",
            accent="#FB7185",
        )

    st.markdown(
        """
        <div class="section-note">
            <strong>Insight Geospasial:</strong> Harga rumah di California sangat dipengaruhi oleh jarak ke pesisir Samudra Pasifik
            dan pusat ekonomi seperti San Francisco Bay Area, Silicon Valley, serta Los Angeles–San Diego.
            Gunakan filter di sidebar kiri untuk membedah segmen wilayah tertentu secara langsung.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Interactive California Map
    map_sample = filtered_df.sample(n=min(len(filtered_df), 4500), random_state=42)
    st.plotly_chart(
        render_geo_map(
            map_sample,
            title=f"Peta Sebaran Harga Properti California (Sampel {len(map_sample):,} Blok • Ukuran = Populasi, Warna = Harga)",
        ),
        use_container_width=True,
    )

    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader("Distribusi Fitur & Deteksi Outlier")
        dist_col = st.selectbox(
            "Pilih fitur numerik untuk dianalisis:",
            options=[TARGET_COL] + NUMERIC_BASE_COLS,
            index=0,
            key="eda_dist_col",
        )
        fig_dist = px.histogram(
            filtered_df,
            x=dist_col,
            nbins=45,
            marginal="box",
            color_discrete_sequence=["#14B8A6"],
            title=f"Distribusi & Boxplot: {dist_col}",
        )
        fig_dist.update_layout(**PLOTLY_LAYOUT_BASE, height=390, showlegend=False)
        st.plotly_chart(fig_dist, use_container_width=True)

    with col_right:
        st.subheader("Perbandingan Harga per Segmen Wilayah")
        fig_ocean = px.violin(
            filtered_df,
            x="ocean_proximity",
            y=TARGET_COL,
            color="ocean_proximity",
            box=True,
            points=False,
            color_discrete_sequence=["#14B8A6", "#38BDF8", "#F59E0B", "#A78BFA", "#FB7185"],
            title="Sebaran Harga Rumah Berdasarkan Kedekatan Laut",
        )
        fig_ocean.update_layout(
            **PLOTLY_LAYOUT_BASE,
            height=390,
            showlegend=False,
            xaxis_title="Kategori Wilayah",
            yaxis_title="Median House Value (USD)",
        )
        st.plotly_chart(fig_ocean, use_container_width=True)

    col_corr, col_scat = st.columns([1, 1.1])

    with col_corr:
        st.subheader("Matriks Korelasi Interaktif")
        corr_method = st.radio("Metode korelasi:", ["pearson", "spearman"], horizontal=True)
        corr_cols = [TARGET_COL] + NUMERIC_BASE_COLS
        corr_matrix = filtered_df[corr_cols].corr(method=corr_method)
        fig_corr = px.imshow(
            corr_matrix,
            text_auto=".2f",
            color_continuous_scale="Tealrose",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title=f"Heatmap Korelasi ({corr_method.capitalize()})",
        )
        fig_corr.update_layout(**PLOTLY_LAYOUT_BASE, height=430)
        st.plotly_chart(fig_corr, use_container_width=True)

    with col_scat:
        st.subheader("Hubungan Fitur terhadap Harga Rumah")
        x_feat = st.selectbox(
            "Pilih fitur sumbu-X:",
            options=["median_income", "housing_median_age", "total_rooms", "population", "households"],
            index=0,
        )
        scat_sample = filtered_df.sample(n=min(len(filtered_df), 3000), random_state=42)
        fig_scat = px.scatter(
            scat_sample,
            x=x_feat,
            y=TARGET_COL,
            color="ocean_proximity",
            opacity=0.62,
            color_discrete_sequence=["#14B8A6", "#38BDF8", "#F59E0B", "#A78BFA", "#FB7185"],
            title=f"{x_feat} vs {TARGET_COL}",
        )
        fig_scat.update_layout(**PLOTLY_LAYOUT_BASE, height=430)
        st.plotly_chart(fig_scat, use_container_width=True)

    with st.expander("📋 Pratinjau Data, Audit Skema, Statistik Deskriptif & Ringkasan Outlier (IQR)", expanded=False):
        sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs(
            ["Pratinjau Data", "Audit Skema", "Statistik Deskriptif", "Tabel Outlier (IQR)"]
        )
        with sub_t1:
            n_preview = st.slider("Jumlah baris pratinjau", 5, 50, 12)
            st.dataframe(filtered_df.head(n_preview), use_container_width=True)
        with sub_t2:
            st.dataframe(get_schema_audit(raw_df), use_container_width=True, hide_index=True)
        with sub_t3:
            st.dataframe(filtered_df.describe().T.round(2), use_container_width=True)
        with sub_t4:
            st.dataframe(get_iqr_outlier_summary(filtered_df), use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 2: PREPROCESSING & FEATURE ENGINEERING
# ===========================================================================
with tab_prep:
    st.subheader("Pipeline Pembersihan Data & Rekayasa Fitur Properti")
    st.markdown(
        """
        <div class="section-note">
            Pada dataset California Housing, beberapa fitur mentah seperti <code>total_rooms</code> dan <code>total_bedrooms</code>
            berupa agregat tingkat blok sehingga kurang bermakna jika berdiri sendiri. Dengan menambahkan rasio tingkat rumah tangga
            serta melakukan <em>Stratified Split</em> berbasis pendapatan dan <em>Pipeline</em> anti-kebocoran data (<em>data leakage</em>),
            akurasi prediksi meningkat signifikan.
        </div>
        """,
        unsafe_allow_html=True,
    )

    eng_df = add_engineered_features(raw_df)
    missing_bedrooms = int(raw_df["total_bedrooms"].isna().sum())
    median_bedrooms = float(raw_df["total_bedrooms"].median())

    p1, p2, p3 = st.columns(3)
    with p1:
        render_kpi_card(
            "Missing Value (total_bedrooms)",
            f"{missing_bedrooms} baris",
            f"Diimputasi dengan median ({median_bedrooms:.0f}) di dalam pipeline",
            accent="#F59E0B",
        )
    with p2:
        render_kpi_card(
            "Fitur Baru (Feature Engineering)",
            "3 Fitur Rasio",
            "rooms_per_household, bedrooms_per_room, population_per_household",
            accent="#14B8A6",
        )
    with p3:
        render_kpi_card(
            "Strategi Split & Encoding",
            "Stratified + One-Hot",
            "Stratified by median_income • StandardScaler + OneHotEncoder",
            accent="#38BDF8",
        )

    st.markdown("#### Dampak Feature Engineering terhadap Korelasi dengan Harga Rumah")
    corr_compare_cols = NUMERIC_BASE_COLS + ENGINEERED_COLS
    corr_target = (
        eng_df[corr_compare_cols + [TARGET_COL]]
        .corr(numeric_only=True)[TARGET_COL]
        .drop(TARGET_COL)
        .reset_index()
    )
    corr_target.columns = ["Fitur", "Korelasi (Pearson)"]
    corr_target["Tipe"] = corr_target["Fitur"].apply(
        lambda c: "Fitur Rekayasa (Baru)" if c in ENGINEERED_COLS else "Fitur Asli"
    )
    corr_target = corr_target.sort_values("Korelasi (Pearson)", ascending=True)

    fig_fe = px.bar(
        corr_target,
        x="Korelasi (Pearson)",
        y="Fitur",
        color="Tipe",
        orientation="h",
        color_discrete_map={"Fitur Rekayasa (Baru)": "#F59E0B", "Fitur Asli": "#38BDF8"},
        title="Perbandingan Korelasi Fitur Asli vs Fitur Rekayasa terhadap median_house_value",
    )
    fig_fe.update_layout(**PLOTLY_LAYOUT_BASE, height=440)
    st.plotly_chart(fig_fe, use_container_width=True)

    col_imp1, col_imp2 = st.columns(2)
    with col_imp1:
        st.markdown("#### Ringkasan Arsitektur Preprocessing")
        pipeline_steps = pd.DataFrame(
            [
                {
                    "Tahap": "1. Feature Engineering",
                    "Kolom": "rooms_per_household, bedrooms_per_room, population_per_household",
                    "Tujuan": "Mengubah agregat blok menjadi rasio per rumah tangga yang lebih prediktif.",
                },
                {
                    "Tahap": "2. Stratified Split",
                    "Kolom": "median_income (5 bin)",
                    "Tujuan": "Menjaga distribusi kelas pendapatan antara data latih dan data uji tetap seimbang.",
                },
                {
                    "Tahap": "3. Median Imputation",
                    "Kolom": "Seluruh fitur numerik (termasuk total_bedrooms)",
                    "Tujuan": "Mengisi 207 nilai kosong tanpa membuang baris & bebas data leakage (fit hanya di train).",
                },
                {
                    "Tahap": "4. Standard Scaling",
                    "Kolom": "Seluruh fitur numerik",
                    "Tujuan": "Menyamakan skala fitur (penting bagi KNN & Ridge Regression).",
                },
                {
                    "Tahap": "5. One-Hot Encoding",
                    "Kolom": "ocean_proximity (5 kategori)",
                    "Tujuan": "Mengonversi variabel kategorikal lokasi menjadi vektor numerik biner.",
                },
            ]
        )
        st.dataframe(pipeline_steps, use_container_width=True, hide_index=True)

    with col_imp2:
        st.markdown("#### Sebaran Fitur Rekayasa: Rasio Kamar Tidur vs Harga")
        fe_sample = eng_df.dropna(subset=["bedrooms_per_room"]).query("bedrooms_per_room < 0.6").sample(
            n=2500, random_state=42
        )
        fig_bpr = px.scatter(
            fe_sample,
            x="bedrooms_per_room",
            y=TARGET_COL,
            color="median_income",
            color_continuous_scale="Teal",
            opacity=0.65,
            title="Rasio Kamar Tidur vs Harga Rumah",
        )
        fig_bpr.update_layout(**PLOTLY_LAYOUT_BASE, height=340)
        st.plotly_chart(fig_bpr, use_container_width=True)

# ===========================================================================
# TAB 3: MODELING & METRICS EVALUATION
# ===========================================================================
with tab_model:
    test_size = test_pct / 100.0
    results, summary_df, X_test, y_test = get_trained_models(
        test_size=test_size,
        use_engineered=use_engineered,
        hgb_max_iter=hgb_max_iter,
        et_estimators=et_estimators,
        knn_k=knn_k,
        ridge_alpha=ridge_alpha,
    )

    best_row = summary_df.iloc[0]
    st.markdown(
        f"""
        <div class="section-note">
            <strong>Model Terbaik Saat Ini:</strong> <strong>{best_row['Model']}</strong> dengan
            <strong>R² = {best_row['R² Score']:.4f}</strong>, <strong>RMSE = ${best_row['RMSE (USD)']:,.2f}</strong>,
            <strong>MAE = ${best_row['MAE (USD)']:,.2f}</strong>, dan <strong>MAPE = {best_row['MAPE (%)']:.2f}%</strong>
            (Feature Engineering: <strong>{'Aktif' if use_engineered else 'Nonaktif'}</strong>, Data Uji: <strong>{test_pct}%</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Leaderboard Perbandingan 4 Algoritma Regresi")
    st.dataframe(
        summary_df.style.format(
            {
                "R² Score": "{:.4f}",
                "RMSE (USD)": "${:,.2f}",
                "MAE (USD)": "${:,.2f}",
                "MAPE (%)": "{:.2f}%",
                "Waktu Latih (detik)": "{:.2f} s",
            }
        ).highlight_max(subset=["R² Score"], color="#134E4A").highlight_min(
            subset=["RMSE (USD)", "MAE (USD)", "MAPE (%)"], color="#134E4A"
        ),
        use_container_width=True,
        hide_index=True,
    )

    mc1, mc2 = st.columns(2)
    with mc1:
        fig_r2 = px.bar(
            summary_df,
            x="Model",
            y="R² Score",
            color="R² Score",
            text="R² Score",
            color_continuous_scale="Teal",
            title="Perbandingan R² Score (Semakin Tinggi Semakin Baik)",
        )
        fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_r2.update_layout(**PLOTLY_LAYOUT_BASE, height=360, yaxis_range=[0, 1.0], coloraxis_showscale=False)
        st.plotly_chart(fig_r2, use_container_width=True)

    with mc2:
        fig_err = go.Figure()
        fig_err.add_trace(
            go.Bar(name="RMSE (USD)", x=summary_df["Model"], y=summary_df["RMSE (USD)"], marker_color="#F59E0B")
        )
        fig_err.add_trace(
            go.Bar(name="MAE (USD)", x=summary_df["Model"], y=summary_df["MAE (USD)"], marker_color="#38BDF8")
        )
        fig_err.update_layout(
            **PLOTLY_LAYOUT_BASE,
            barmode="group",
            title="Perbandingan Error RMSE & MAE",
            yaxis_title="Error (USD)",
            height=360,
        )
        st.plotly_chart(fig_err, use_container_width=True)

    st.divider()
    st.subheader("Diagnostik Mendalam per Model")
    selected_model_key = st.selectbox(
        "Pilih algoritma untuk melihat diagnostik residual & kepentingan fitur:",
        options=list(MODEL_CATALOG.keys()),
        format_func=lambda k: f"{MODEL_CATALOG[k]['label']} — {MODEL_CATALOG[k]['family']}",
    )
    res = results[selected_model_key]
    st.caption(MODEL_CATALOG[selected_model_key]["desc"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("R² Score", f"{res.r2:.4f}", "Proporsi varians yang dijelaskan")
    with k2:
        render_kpi_card("RMSE", f"${res.rmse:,.0f}", "Root Mean Squared Error", accent="#F59E0B")
    with k3:
        render_kpi_card("MAE", f"${res.mae:,.0f}", "Mean Absolute Error", accent="#38BDF8")
    with k4:
        render_kpi_card("MAPE", f"{res.mape:.2f}%", f"Waktu latih: {res.train_time:.2f} detik", accent="#A78BFA")

    # Sample for snappy interactive scatter
    rng = np.random.default_rng(42)
    idx_diag = rng.choice(len(res.y_test), size=min(len(res.y_test), 2000), replace=False)
    diag_df = pd.DataFrame(
        {
            "Harga Aktual (USD)": res.y_test[idx_diag],
            "Harga Prediksi (USD)": res.y_pred[idx_diag],
            "Residual (Aktual - Prediksi)": res.residuals[idx_diag],
        }
    )

    d1, d2 = st.columns(2)
    with d1:
        fig_avp = px.scatter(
            diag_df,
            x="Harga Aktual (USD)",
            y="Harga Prediksi (USD)",
            opacity=0.5,
            color_discrete_sequence=["#14B8A6"],
            title=f"Harga Aktual vs Prediksi ({res.label})",
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[15000, 500000],
                y=[15000, 500000],
                mode="lines",
                name="Garis Ideal (y = x)",
                line=dict(color="#F59E0B", dash="dash", width=2),
            )
        )
        fig_avp.update_layout(**PLOTLY_LAYOUT_BASE, height=390)
        st.plotly_chart(fig_avp, use_container_width=True)

    with d2:
        fig_res = px.histogram(
            diag_df,
            x="Residual (Aktual - Prediksi)",
            nbins=45,
            color_discrete_sequence=["#38BDF8"],
            title=f"Distribusi Residual ({res.label})",
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="#F59E0B", line_width=2)
        fig_res.update_layout(**PLOTLY_LAYOUT_BASE, height=390, showlegend=False)
        st.plotly_chart(fig_res, use_container_width=True)

    st.markdown("#### Kepentingan Fitur (Permutation Feature Importance)")
    imp_df = get_perm_importance(
        selected_model_key, test_size, use_engineered, hgb_max_iter, et_estimators, knn_k, ridge_alpha
    )
    fig_imp = px.bar(
        imp_df.sort_values("Penurunan R² (Importance)", ascending=True),
        x="Penurunan R² (Importance)",
        y="Fitur",
        error_x="Std",
        orientation="h",
        color="Penurunan R² (Importance)",
        color_continuous_scale="Teal",
        title=f"Dampak Pengacakan Fitur terhadap R² ({res.label})",
    )
    fig_imp.update_layout(**PLOTLY_LAYOUT_BASE, height=400, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

# ===========================================================================
# TAB 4: INTERACTIVE PRICE CALCULATOR & WHAT-IF SIMULATOR
# ===========================================================================
with tab_sim:
    st.subheader("Kalkulator Estimasi Harga & Simulasi Sensitivitas (What-If)")
    st.markdown(
        """
        <div class="section-note">
            Pilih salah satu <strong>Preset Kawasan California</strong> untuk mengisi koordinat dan profil hunian secara otomatis,
            lalu sesuaikan parameter untuk melihat estimasi harga, rentang kepercayaan, posisi di peta, serta kurva sensitivitas pendapatan.
        </div>
        """,
        unsafe_allow_html=True,
    )

    sim_col_preset, sim_col_model = st.columns([1.4, 1])
    with sim_col_preset:
        preset_name = st.selectbox(
            "📍 Pilih Preset Kawasan California:",
            options=list(CALIFORNIA_PRESETS.keys()),
            index=0,
        )
        preset = CALIFORNIA_PRESETS[preset_name]
        st.caption(preset["desc"])
    with sim_col_model:
        sim_model_key = st.selectbox(
            "🤖 Model Prediksi yang Digunakan:",
            options=list(MODEL_CATALOG.keys()),
            index=0,
            format_func=lambda k: f"{MODEL_CATALOG[k]['label']} (R²: {results[k].r2:.3f})",
        )

    left_form, right_out = st.columns([1.05, 1.15], gap="large")

    with left_form:
        st.markdown("#### Parameter Properti & Lingkungan")
        f1, f2 = st.columns(2)
        with f1:
            in_lon = st.number_input("Longitude", min_value=-124.5, max_value=-114.0, value=float(preset["longitude"]), step=0.05)
            in_age = st.slider("Usia Median Rumah (Tahun)", 1, 52, int(preset["housing_median_age"]))
            in_rooms = st.number_input("Total Rooms (per Blok)", min_value=50.0, max_value=30000.0, value=float(preset["total_rooms"]), step=100.0)
            in_pop = st.number_input("Populasi Blok", min_value=20.0, max_value=25000.0, value=float(preset["population"]), step=50.0)
        with f2:
            in_lat = st.number_input("Latitude", min_value=32.5, max_value=42.0, value=float(preset["latitude"]), step=0.05)
            in_income = st.slider("Median Income (x $10.000/thn)", 0.5, 15.0, float(preset["median_income"]), step=0.1)
            in_bedrooms = st.number_input("Total Bedrooms (per Blok)", min_value=10.0, max_value=6000.0, value=float(preset["total_bedrooms"]), step=20.0)
            in_households = st.number_input("Jumlah Rumah Tangga", min_value=10.0, max_value=6000.0, value=float(preset["households"]), step=20.0)

        ocean_idx = all_ocean.index(preset["ocean_proximity"]) if preset["ocean_proximity"] in all_ocean else 0
        in_ocean = st.selectbox(
            "Kategori Kedekatan Laut (ocean_proximity)",
            options=all_ocean,
            index=ocean_idx,
            format_func=lambda x: f"{x} — {OCEAN_LABELS_ID.get(x, x)}",
        )

        # Build input row
        input_raw = pd.DataFrame(
            [
                {
                    "longitude": in_lon,
                    "latitude": in_lat,
                    "housing_median_age": float(in_age),
                    "total_rooms": float(in_rooms),
                    "total_bedrooms": float(in_bedrooms),
                    "population": float(in_pop),
                    "households": float(in_households),
                    "median_income": float(in_income),
                    "ocean_proximity": in_ocean,
                }
            ]
        )
        input_feat = add_engineered_features(input_raw) if use_engineered else input_raw.copy()

        st.markdown("##### Rasio Hunian Terhitung Otomatis")
        r_c1, r_c2, r_c3 = st.columns(3)
        r_c1.metric("Ruang / Rumah Tangga", f"{in_rooms / max(in_households, 1):.2f}")
        r_c2.metric("Rasio Kamar Tidur", f"{(in_bedrooms / max(in_rooms, 1)) * 100:.1f}%")
        r_c3.metric("Penghuni / Rumah Tangga", f"{in_pop / max(in_households, 1):.2f}")

    # Run live prediction
    chosen_res = results[sim_model_key]
    pred_value = float(np.clip(chosen_res.pipeline.predict(input_feat)[0], 14_999.0, 500_001.0))
    low_est = max(14_999.0, pred_value - chosen_res.mae)
    high_est = min(500_001.0, pred_value + chosen_res.mae)
    tier_label, tier_color = classify_price_tier(pred_value)

    ca_median = float(raw_df[TARGET_COL].median())
    region_median = float(raw_df.loc[raw_df["ocean_proximity"] == in_ocean, TARGET_COL].median())
    diff_ca_pct = ((pred_value - ca_median) / ca_median) * 100
    diff_reg_pct = ((pred_value - region_median) / region_median) * 100

    with right_out:
        st.markdown(
            f"""
            <div class="result-box">
                <div class="kpi-label">ESTIMASI NILAI MEDIAN RUMAH ({chosen_res.label})</div>
                <div style="font-size: 2.45rem; font-weight: 800; color: #F8FAFC; line-height: 1.1; margin: 0.25rem 0;">
                    ${pred_value:,.0f}
                </div>
                <div style="color: #CBD5E1; font-size: 0.92rem;">
                    Rentang Estimasi Realistis (±1 MAE): <strong>${low_est:,.0f}</strong> — <strong>${high_est:,.0f}</strong>
                </div>
                <div class="tier-pill" style="background: {tier_color}22; color: {tier_color}; border: 1px solid {tier_color}66;">
                    Segmen: {tier_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        b1, b2, b3 = st.columns(3)
        b1.metric("vs Median CA", f"${ca_median / 1000:.1f}k", f"{diff_ca_pct:+.1f}%")
        b2.metric(f"vs {in_ocean}", f"${region_median / 1000:.1f}k", f"{diff_reg_pct:+.1f}%")
        b3.metric("R² Model", f"{chosen_res.r2:.3f}", f"±${chosen_res.mae / 1000:.1f}k")

        # Mini map showing pin location
        pin_df = pd.DataFrame(
            [{"latitude": in_lat, "longitude": in_lon, "label": f"Lokasi Estimasi (${pred_value:,.0f})"}]
        )
        fig_pin = px.scatter_map(
            pin_df,
            lat="latitude",
            lon="longitude",
            hover_name="label",
            zoom=6.2,
            center={"lat": in_lat, "lon": in_lon},
            map_style="carto-darkmatter",
            color_discrete_sequence=["#F59E0B"],
        )
        fig_pin.update_traces(marker=dict(size=16))
        fig_pin.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=8, b=0),
            height=230,
        )
        st.plotly_chart(fig_pin, use_container_width=True)

    # What-If Sensitivity Curve
    st.markdown("#### 📊 Simulasi Sensitivitas (What-If): Pengaruh Pendapatan terhadap Estimasi Harga")
    income_grid = np.linspace(1.0, 12.0, 45)
    whatif_rows = pd.concat([input_raw] * len(income_grid), ignore_index=True)
    whatif_rows["median_income"] = income_grid
    whatif_feat = add_engineered_features(whatif_rows) if use_engineered else whatif_rows
    whatif_preds = np.clip(chosen_res.pipeline.predict(whatif_feat), 14_999.0, 500_001.0)

    fig_wi = go.Figure()
    fig_wi.add_trace(
        go.Scatter(
            x=income_grid * 10_000,
            y=whatif_preds,
            mode="lines",
            name="Kurva Estimasi Harga",
            line=dict(color="#14B8A6", width=3),
            fill="tozeroy",
            fillcolor="rgba(20, 184, 166, 0.14)",
        )
    )
    fig_wi.add_trace(
        go.Scatter(
            x=[in_income * 10_000],
            y=[pred_value],
            mode="markers+text",
            name="Input Anda Saat Ini",
            marker=dict(color="#F59E0B", size=13, line=dict(color="#FFFFFF", width=2)),
            text=[f"  ${pred_value:,.0f}"],
            textposition="top center",
        )
    )
    fig_wi.update_layout(
        **PLOTLY_LAYOUT_BASE,
        xaxis_title="Pendapatan Median Rumah Tangga (USD / Tahun)",
        yaxis_title="Estimasi Harga Rumah (USD)",
        xaxis_tickprefix="$",
        yaxis_tickprefix="$",
        height=330,
    )
    st.plotly_chart(fig_wi, use_container_width=True)
