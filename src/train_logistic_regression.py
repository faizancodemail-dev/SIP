"""Train and evaluate the Logistic Regression forest fire prediction model."""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from training_utils import LR_FEATURES, train_and_save_model


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("select", ColumnTransformer([("num", StandardScaler(), LR_FEATURES)], remainder="drop")),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )


def main() -> None:
    train_and_save_model("logistic_regression", build_pipeline())


if __name__ == "__main__":
    main()
