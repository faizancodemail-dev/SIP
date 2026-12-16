"""Inspect all saved .joblib forest fire models and run sample predictions."""

from pathlib import Path
import joblib
import pandas as pd

MODELS_DIR = Path("models")


def inspect_model(path: Path) -> None:
    pipe = joblib.load(path)
    clf = pipe.named_steps["clf"]
    print(f"\n=== {path.name} ({path.stat().st_size / 1e6:.2f} MB) ===")
    print("Model type:", type(clf).__name__)
    print("Key params:", {k: v for k, v in clf.get_params().items() if k in {
        "n_estimators", "max_depth", "min_samples_leaf", "learning_rate",
        "class_weight", "scale_pos_weight", "C", "max_iter"
    }})
    if hasattr(clf, "feature_importances_"):
        cols = pipe.named_steps["select"].transformers[0][2]
        print("Feature importances:", dict(zip(cols, [round(float(x), 4) for x in clf.feature_importances_])))
    elif hasattr(clf, "coef_"):
        cols = pipe.named_steps["select"].transformers[0][2]
        print("Coefficients:", dict(zip(cols, [round(float(x), 4) for x in clf.coef_[0]])))


def main() -> None:
    model_files = sorted(MODELS_DIR.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError(f"No .joblib files found in {MODELS_DIR}")

    for path in model_files:
        inspect_model(path)

    # Sample prediction: hot/dry/windy April day vs cool/wet August monsoon day
    sample = pd.DataFrame(
        [
            {"temperature_c": 34.5, "relative_humidity": 25.0, "wind_speed": 3.8, "rainfall_mm": 5.0, "month": 4, "month_sin": 0.866, "month_cos": -0.5},
            {"temperature_c": 26.0, "relative_humidity": 85.0, "wind_speed": 2.5, "rainfall_mm": 280.0, "month": 8, "month_sin": -0.866, "month_cos": -0.5},
        ]
    )
    print("\n=== Sample Fire Probability Predictions ===")
    for path in model_files:
        pipe = joblib.load(path)
        probs = pipe.predict_proba(sample)[:, 1]
        print(f"{path.stem:20s} -> Apr hot/dry: {probs[0]:.3f} | Aug monsoon: {probs[1]:.3f}")


if __name__ == "__main__":
    main()
