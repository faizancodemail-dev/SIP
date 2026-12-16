"""Interactive forest fire prediction script (terminal input only).

Run the file directly (or click the Play button), pick a model,
enter the weather inputs in the terminal, and view the prediction.
"""

from pathlib import Path
from typing import Dict, Optional
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_CHOICES = [
    ("1", "logistic_regression", "Logistic Regression"),
    ("2", "decision_tree", "Decision Tree"),
    ("3", "random_forest", "Random Forest"),
    ("4", "xgboost", "XGBoost"),
]


def load_val_threshold(model_name: str) -> float:
    """Read the validation-tuned threshold from reports/<model_name>_metrics.csv."""
    metrics_path = REPORTS_DIR / f"{model_name}_metrics.csv"
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        tuned = df[df["model"].astype(str).str.contains("val-tuned", na=False)]
        if not tuned.empty:
            return float(tuned.iloc[0]["threshold"])
    return 0.50


def build_feature_row(
    temp_c: float, rh_pct: float, wind_ms: float, rainfall_mm: float, month: int
) -> pd.DataFrame:
    angle = 2.0 * np.pi * month / 12.0
    return pd.DataFrame(
        [
            {
                "temperature_c": float(temp_c),
                "relative_humidity": float(rh_pct),
                "wind_speed": float(wind_ms),
                "rainfall_mm": float(rainfall_mm),
                "month": int(month),
                "month_sin": float(np.sin(angle)),
                "month_cos": float(np.cos(angle)),
            }
        ]
    )


def risk_band(prob: float) -> str:
    if prob >= 0.70:
        return "VERY HIGH"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.25:
        return "MODERATE"
    return "LOW"


def prompt_float(label: str, min_val: Optional[float] = None, max_val: Optional[float] = None) -> float:
    while True:
        raw = input(f"  {label}: ").strip()
        try:
            val = float(raw)
        except ValueError:
            print("    Please enter a valid number.")
            continue
        if min_val is not None and val < min_val:
            print(f"    Value must be >= {min_val}.")
            continue
        if max_val is not None and val > max_val:
            print(f"    Value must be <= {max_val}.")
            continue
        return val


def prompt_month() -> int:
    while True:
        raw = input("  Month (1-12): ").strip()
        try:
            month = int(raw)
        except ValueError:
            print("    Please enter an integer from 1 to 12.")
            continue
        if 1 <= month <= 12:
            return month
        print("    Month must be between 1 and 12.")


def select_models() -> Optional[list]:
    print("\nSelect a model:")
    for num, _, label in MODEL_CHOICES:
        print(f"  [{num}] {label}")
    print("  [5] Compare ALL 4 models")
    print("  [q] Quit")

    mapping = {num: name for num, name, _ in MODEL_CHOICES}
    while True:
        choice = input("Enter choice (1-5 or q): ").strip().lower()
        if choice in {"q", "quit", "exit"}:
            return None
        if choice == "5":
            return [name for _, name, _ in MODEL_CHOICES]
        if choice in mapping:
            return [mapping[choice]]
        print("  Invalid choice. Enter 1-5 or q.")


def predict_for_models(
    model_names: list,
    features: pd.DataFrame,
    cache: Dict[str, object],
) -> None:
    print("\n--- Prediction Result ---")
    for name in model_names:
        model_path = MODELS_DIR / f"{name}.joblib"
        if not model_path.exists():
            print(f"  {name}: model file missing ({model_path})")
            continue
        if name not in cache:
            cache[name] = joblib.load(model_path)

        pipe = cache[name]
        prob = float(pipe.predict_proba(features)[:, 1][0])
        thr_tuned = load_val_threshold(name)
        pred_default = "FIRE" if prob >= 0.50 else "NO FIRE"
        pred_tuned = "FIRE" if prob >= thr_tuned else "NO FIRE"

        print(
            f"  {name:20s} | Fire Prob: {prob * 100:5.1f}% | Risk: {risk_band(prob):9s} | "
            f"@0.50: {pred_default:7s} | @{thr_tuned:.2f}(tuned): {pred_tuned}"
        )


def main() -> None:
    cache: Dict[str, object] = {}
    print("=== India Forest Fire Prediction ===")

    while True:
        selected = select_models()
        if selected is None:
            print("Goodbye.")
            break

        print("\nEnter monthly weather conditions:")
        temp_c = prompt_float("Temperature (°C)", min_val=-30.0, max_val=60.0)
        rh_pct = prompt_float("Relative Humidity (%)", min_val=0.0, max_val=100.0)
        wind_ms = prompt_float("Wind Speed (m/s)", min_val=0.0, max_val=100.0)
        rainfall_mm = prompt_float("Monthly Rainfall (mm)", min_val=0.0, max_val=5000.0)
        month = prompt_month()

        row = build_feature_row(temp_c, rh_pct, wind_ms, rainfall_mm, month)
        predict_for_models(selected, row, cache)

        again = input("\nPredict another? (y/n): ").strip().lower()
        if again not in {"y", "yes", ""}:
            print("Goodbye.")
            break


if __name__ == "__main__":
    main()
