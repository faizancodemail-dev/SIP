"""Train and evaluate the Decision Tree forest fire prediction model."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from training_utils import TREE_FEATURES, train_and_save_model


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("select", ColumnTransformer([("num", "passthrough", TREE_FEATURES)], remainder="drop")),
            (
                "clf",
                DecisionTreeClassifier(
                    max_depth=8,
                    min_samples_leaf=50,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    train_and_save_model("decision_tree", build_pipeline())


if __name__ == "__main__":
    main()
