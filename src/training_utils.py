"""Shared data loading, splitting, threshold tuning, and evaluation helpers
used across the individual model training scripts.
"""

from pathlib import Path
from typing import Callable, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

DATASET_PATH = Path("data/india_fire_weather_2015_2024.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

BASE_WEATHER_COLS = ["temperature_c", "relative_humidity", "wind_speed", "rainfall_mm"]
TREE_FEATURES = BASE_WEATHER_COLS + ["month"]
LR_FEATURES = BASE_WEATHER_COLS + ["month_sin", "month_cos"]
ALL_FEATURE_COLS = BASE_WEATHER_COLS + ["month", "month_sin", "month_cos"]


def add_cyclical_month(df: pd.DataFrame) -> pd.DataFrame:
    """Add sine/cosine cyclical encodings for calendar month (1-12)."""
    out = df.copy()
    angle = 2.0 * np.pi * out["month"] / 12.0
    out["month_sin"] = np.sin(angle)
    out["month_cos"] = np.cos(angle)
    return out


def load_temporal_splits(
    dataset_path: Path = DATASET_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load the India fire-weather Parquet dataset and split chronologically:
    Train (2015-2021), Validation (2022), and Test (2023-2024).
    """
    df = add_cyclical_month(pd.read_parquet(dataset_path))
    train_df = df[df["year"] <= 2021]
    val_df = df[df["year"] == 2022]
    test_df = df[df["year"] >= 2023]

    return (
        train_df[ALL_FEATURE_COLS],
        val_df[ALL_FEATURE_COLS],
        test_df[ALL_FEATURE_COLS],
        train_df["fire"].values,
        val_df["fire"].values,
        test_df["fire"].values,
    )


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold maximizing F1 score on the validation split."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2 * precision[:-1] * recall[:-1]) / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1_scores))])


def compute_metrics(name: str, y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute imbalance-aware classification metrics and confusion matrix counts."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "model": name,
        "threshold": round(threshold, 4),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def train_and_save_model(
    model_name: str,
    pipeline_or_factory: Union[Pipeline, Callable[[np.ndarray], Pipeline]],
) -> pd.DataFrame:
    """Fit a single model pipeline, save it to models/<model_name>.joblib,
    evaluate at 0.50 and validation-tuned thresholds, and save its metrics CSV.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test = load_temporal_splits()
    pipeline = pipeline_or_factory(y_train) if callable(pipeline_or_factory) else pipeline_or_factory
    print(f"Training {model_name} on {len(X_train):,} rows ({int(y_train.sum()):,} fires)...")
    pipeline.fit(X_train, y_train)

    model_path = MODELS_DIR / f"{model_name}.joblib"
    joblib.dump(pipeline, model_path)

    val_prob = pipeline.predict_proba(X_val)[:, 1]
    best_thr = find_best_f1_threshold(y_val, val_prob)

    test_prob = pipeline.predict_proba(X_test)[:, 1]
    metrics_df = pd.DataFrame(
        [
            compute_metrics(f"{model_name} (thr=0.50)", y_test, test_prob, 0.50),
            compute_metrics(f"{model_name} (val-tuned)", y_test, test_prob, best_thr),
        ]
    )

    metrics_path = REPORTS_DIR / f"{model_name}_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"Saved model -> {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved metrics -> {metrics_path}")
    print(metrics_df.to_string(index=False))
    return metrics_df
