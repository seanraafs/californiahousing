from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "housing.csv"

NUMERIC_BASE_COLS = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
]

ENGINEERED_COLS = [
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
]

CATEGORICAL_COLS = ["ocean_proximity"]
TARGET_COL = "median_house_value"

COLUMN_DESCRIPTIONS = {
    "longitude": "Garis bujur lokasi blok hunian (semakin ke barat nilai semakin negatif).",
    "latitude": "Garis lintang lokasi blok hunian (semakin ke utara nilai semakin besar).",
    "housing_median_age": "Usia median bangunan rumah dalam satu blok (tahun).",
    "total_rooms": "Total seluruh ruangan dari seluruh rumah di dalam satu blok.",
    "total_bedrooms": "Total kamar tidur di dalam satu blok (terdapat 207 nilai kosong).",
    "population": "Jumlah total penduduk yang tinggal di dalam satu blok.",
    "households": "Jumlah total rumah tangga (keluarga) di dalam satu blok.",
    "median_income": "Pendapatan median rumah tangga (dalam satuan puluhan ribu USD).",
    "median_house_value": "Target: Nilai median harga rumah di blok tersebut (USD).",
    "ocean_proximity": "Kategori kedekatan lokasi blok terhadap pantai/laut.",
}

OCEAN_LABELS_ID = {
    "<1H OCEAN": "< 1 Jam ke Laut",
    "INLAND": "Pedalaman (Inland)",
    "NEAR OCEAN": "Dekat Samudra",
    "NEAR BAY": "Dekat Teluk (Bay)",
    "ISLAND": "Pulau (Island)",
}

CALIFORNIA_PRESETS = {
    "San Francisco Bay Area": {
        "longitude": -122.25,
        "latitude": 37.80,
        "housing_median_age": 38.0,
        "total_rooms": 2450.0,
        "total_bedrooms": 460.0,
        "population": 1050.0,
        "households": 430.0,
        "median_income": 6.40,
        "ocean_proximity": "NEAR BAY",
        "desc": "Kawasan urban bernilai tinggi dekat Teluk San Francisco dengan pendapatan median tinggi.",
    },
    "Los Angeles Metro (<1H Ocean)": {
        "longitude": -118.30,
        "latitude": 34.05,
        "housing_median_age": 32.0,
        "total_rooms": 2200.0,
        "total_bedrooms": 480.0,
        "population": 1450.0,
        "households": 460.0,
        "median_income": 4.20,
        "ocean_proximity": "<1H OCEAN",
        "desc": "Metropolitan padat di California Selatan dengan akses kurang dari 1 jam ke pantai.",
    },
    "San Diego Coastal": {
        "longitude": -117.20,
        "latitude": 32.78,
        "housing_median_age": 24.0,
        "total_rooms": 2900.0,
        "total_bedrooms": 540.0,
        "population": 1200.0,
        "households": 510.0,
        "median_income": 5.10,
        "ocean_proximity": "NEAR OCEAN",
        "desc": "Hunian pesisir California Selatan dengan bangunan relatif lebih baru.",
    },
    "Sacramento / Central Valley (Inland)": {
        "longitude": -121.45,
        "latitude": 38.55,
        "housing_median_age": 22.0,
        "total_rooms": 2350.0,
        "total_bedrooms": 440.0,
        "population": 1150.0,
        "households": 410.0,
        "median_income": 3.15,
        "ocean_proximity": "INLAND",
        "desc": "Kawasan pedalaman dengan harga rumah lebih terjangkau dibanding pesisir.",
    },
    "Silicon Valley Premium": {
        "longitude": -122.05,
        "latitude": 37.35,
        "housing_median_age": 26.0,
        "total_rooms": 3100.0,
        "total_bedrooms": 520.0,
        "population": 1300.0,
        "households": 490.0,
        "median_income": 8.50,
        "ocean_proximity": "<1H OCEAN",
        "desc": "Pusat teknologi dengan pendapatan rumah tangga sangat tinggi.",
    },
}


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    safe_households = out["households"].replace(0, np.nan)
    safe_rooms = out["total_rooms"].replace(0, np.nan)

    out["rooms_per_household"] = out["total_rooms"] / safe_households
    out["bedrooms_per_room"] = out["total_bedrooms"] / safe_rooms
    out["population_per_household"] = out["population"] / safe_households
    return out


def get_schema_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        missing = int(df[col].isna().sum())
        rows.append(
            {
                "Kolom": col,
                "Tipe Data": str(df[col].dtype),
                "Nilai Unik": int(df[col].nunique(dropna=True)),
                "Missing": missing,
                "Missing (%)": round((missing / n) * 100, 2) if n else 0.0,
                "Deskripsi": COLUMN_DESCRIPTIONS.get(col, "Fitur turunan hasil feature engineering."),
            }
        )
    return pd.DataFrame(rows)


def get_iqr_outlier_summary(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    cols = columns or (NUMERIC_BASE_COLS + [TARGET_COL])
    records = []
    for col in cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())
        records.append(
            {
                "Fitur": col,
                "Q1": round(float(q1), 2),
                "Median": round(float(series.median()), 2),
                "Q3": round(float(q3), 2),
                "Batas Bawah": round(float(lower), 2),
                "Batas Atas": round(float(upper), 2),
                "Jumlah Outlier": outlier_count,
                "Persentase (%)": round((outlier_count / len(series)) * 100, 2) if len(series) else 0.0,
            }
        )
    return pd.DataFrame(records)


def classify_price_tier(price: float) -> tuple[str, str]:
    if price < 150_000:
        return "Ekonomis (Entry-Level)", "#38BDF8"
    if price < 260_000:
        return "Menengah (Mid-Market)", "#14B8A6"
    if price < 380_000:
        return "Menengah Atas (Upper-Mid)", "#F59E0B"
    return "Premium / Mewah (Luxury)", "#F43F5E"
