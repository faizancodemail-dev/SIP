"""Train and evaluate the Random Forest forest fire prediction model."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from training_utils import TREE_FEATURES, train_and_save_model


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("select", ColumnTransformer([("num", "passthrough", TREE_FEATURES)], remainder="drop")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=30,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    train_and_save_model("random_forest", build_pipeline())


if __name__ == "__main__":
    main()
