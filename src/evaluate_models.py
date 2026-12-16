"""Aggregate saved per-model metrics and generate comparison plots
(ROC curve, Precision-Recall curve, and tree feature importances) from models/*.joblib.
"""

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from training_utils import MODELS_DIR, REPORTS_DIR, TREE_FEATURES, load_temporal_splits

MODEL_ORDER = ["logistic_regression", "decision_tree", "random_forest", "xgboost"]


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _, _, X_test, _, _, y_test = load_temporal_splits()

    metric_frames = []
    roc_curves = {}
    pr_curves = {}
    importances = {}

    for name in MODEL_ORDER:
        metrics_path = REPORTS_DIR / f"{name}_metrics.csv"
        model_path = MODELS_DIR / f"{name}.joblib"
        if not model_path.exists():
            print(f"Skipping missing model: {model_path}")
            continue

        if metrics_path.exists():
            metric_frames.append(pd.read_csv(metrics_path))

        pipe = joblib.load(model_path)
        test_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, test_prob)
        prec, rec, _ = precision_recall_curve(y_test, test_prob)
        roc_curves[name] = (fpr, tpr, roc_auc_score(y_test, test_prob))
        pr_curves[name] = (rec, prec, average_precision_score(y_test, test_prob))

        clf = pipe.named_steps["clf"]
        if hasattr(clf, "feature_importances_"):
            importances[name] = pd.Series(clf.feature_importances_, index=TREE_FEATURES)

    if metric_frames:
        summary_df = pd.concat(metric_frames, ignore_index=True)
        summary_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
        print("=== Combined Test Set (2023-2024) Evaluation Summary ===")
        print(summary_df.to_string(index=False))

    if roc_curves:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for name, (fpr, tpr, auc) in roc_curves.items():
            axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
        axes[0].set_title("ROC Curve (Test 2023-2024)")
        axes[0].set_xlabel("False Positive Rate")
        axes[0].set_ylabel("True Positive Rate (Recall)")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        baseline_pr = float(y_test.mean())
        for name, (rec, prec, ap) in pr_curves.items():
            axes[1].plot(rec, prec, label=f"{name} (PR-AUC={ap:.3f})")
        axes[1].axhline(baseline_pr, color="k", linestyle="--", alpha=0.5, label=f"Baseline={baseline_pr:.3f}")
        axes[1].set_title("Precision-Recall Curve (Test 2023-2024)")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "roc_pr_curves.png", dpi=150)
        plt.close()

    if importances:
        tree_imp = pd.DataFrame(importances)
        ax = tree_imp.plot(kind="bar", figsize=(9, 5))
        ax.set_title("Feature Importances Across Tree Models")
        ax.set_ylabel("Importance")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "feature_importances.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
