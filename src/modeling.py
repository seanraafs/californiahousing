from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_utils import (
    CATEGORICAL_COLS,
    ENGINEERED_COLS,
    NUMERIC_BASE_COLS,
    TARGET_COL,
    add_engineered_features,
)

MODEL_CATALOG = {
    "HistGradientBoosting": {
        "label": "HistGradientBoosting Regressor",
        "family": "Gradient Boosting (Histogram)",
        "desc": "Algoritma boosting berbasis histogram yang sangat cepat dan akurat untuk data tabular berukuran besar.",
    },
    "ExtraTrees": {
        "label": "Extra Trees Regressor",
        "family": "Bagging / Randomized Ensemble",
        "desc": "Ensemble pohon keputusan dengan pemisahan acak ekstrem untuk menekan varians dan overfitting.",
    },
    "KNN": {
        "label": "K-Nearest Neighbors (KNN)",
        "family": "Instance-Based / Non-Parametric",
        "desc": "Memprediksi harga berdasarkan kemiripan tetangga terdekat (koordinat, pendapatan, dan fitur hunian).",
    },
    "Ridge": {
        "label": "Ridge Regression (L2)",
        "family": "Regularized Linear Model",
        "desc": "Model regresi linear dengan regularisasi L2 sebagai baseline yang stabil terhadap multikolinearitas.",
    },
}


@dataclass
class ModelResult:
    key: str
    label: str
    family: str
    pipeline: Pipeline
    r2: float
    rmse: float
    mae: float
    mape: float
    train_time: float
    y_test: np.ndarray
    y_pred: np.ndarray
    residuals: np.ndarray
    residual_std: float


def _build_estimator(model_key: str, random_state: int = 42, **params):
    if model_key == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            max_iter=int(params.get("hgb_max_iter", 220)),
            learning_rate=float(params.get("hgb_lr", 0.08)),
            max_leaf_nodes=int(params.get("hgb_leaves", 45)),
            random_state=random_state,
        )
    if model_key == "ExtraTrees":
        return ExtraTreesRegressor(
            n_estimators=int(params.get("et_estimators", 80)),
            max_depth=int(params.get("et_max_depth", 20)),
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        )
    if model_key == "KNN":
        return KNeighborsRegressor(
            n_neighbors=int(params.get("knn_k", 11)),
            weights="distance",
            n_jobs=-1,
        )
    if model_key == "Ridge":
        return Ridge(alpha=float(params.get("ridge_alpha", 10.0)))
    raise ValueError(f"Unknown model key: {model_key}")


def build_preprocessor(use_engineered: bool = True) -> tuple[ColumnTransformer, list[str]]:
    num_cols = list(NUMERIC_BASE_COLS) + (list(ENGINEERED_COLS) if use_engineered else [])
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
    return preprocessor, num_cols + CATEGORICAL_COLS


def train_and_evaluate_all(
    raw_df: pd.DataFrame,
    test_size: float = 0.2,
    use_engineered: bool = True,
    random_state: int = 42,
    **hyperparams,
) -> tuple[dict[str, ModelResult], pd.DataFrame, pd.DataFrame, pd.Series]:
    df = add_engineered_features(raw_df) if use_engineered else raw_df.copy()
    _, feature_cols = build_preprocessor(use_engineered=use_engineered)

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    # Stratify by income bins so train/test preserve California economic distribution
    income_bins = pd.cut(
        df["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=income_bins,
    )

    results: dict[str, ModelResult] = {}
    summary_rows = []

    for key, meta in MODEL_CATALOG.items():
        preprocessor, _ = build_preprocessor(use_engineered=use_engineered)
        estimator = _build_estimator(key, random_state=random_state, **hyperparams)
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", estimator),
            ]
        )

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        preds = pipe.predict(X_test)
        preds = np.clip(preds, 14_999.0, 500_001.0)
        y_true = y_test.to_numpy()
        residuals = y_true - preds

        r2 = float(r2_score(y_true, preds))
        rmse = float(root_mean_squared_error(y_true, preds))
        mae = float(mean_absolute_error(y_true, preds))
        mape = float(mean_absolute_percentage_error(y_true, preds) * 100.0)
        res_std = float(np.std(residuals))

        results[key] = ModelResult(
            key=key,
            label=meta["label"],
            family=meta["family"],
            pipeline=pipe,
            r2=r2,
            rmse=rmse,
            mae=mae,
            mape=mape,
            train_time=elapsed,
            y_test=y_true,
            y_pred=preds,
            residuals=residuals,
            residual_std=res_std,
        )

        summary_rows.append(
            {
                "Model": meta["label"],
                "Keluarga Algoritma": meta["family"],
                "R² Score": round(r2, 4),
                "RMSE (USD)": round(rmse, 2),
                "MAE (USD)": round(mae, 2),
                "MAPE (%)": round(mape, 2),
                "Waktu Latih (detik)": round(elapsed, 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values("R² Score", ascending=False).reset_index(drop=True)
    return results, summary_df, X_test, y_test


def compute_permutation_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_size: int = 1200,
    random_state: int = 42,
) -> pd.DataFrame:
    if len(X_test) > sample_size:
        idx = X_test.sample(n=sample_size, random_state=random_state).index
        X_sub = X_test.loc[idx]
        y_sub = y_test.loc[idx]
    else:
        X_sub = X_test
        y_sub = y_test

    perm = permutation_importance(
        pipeline,
        X_sub,
        y_sub,
        n_repeats=5,
        random_state=random_state,
        scoring="r2",
        n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "Fitur": X_sub.columns,
            "Penurunan R² (Importance)": perm.importances_mean,
            "Std": perm.importances_std,
        }
    ).sort_values("Penurunan R² (Importance)", ascending=False)
    return imp_df.reset_index(drop=True)
