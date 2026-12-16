"""Train and evaluate the XGBoost forest fire prediction model."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from training_utils import TREE_FEATURES, train_and_save_model


def build_pipeline(y_train: np.ndarray) -> Pipeline:
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    return Pipeline(
        [
            ("select", ColumnTransformer([("num", "passthrough", TREE_FEATURES)], remainder="drop")),
            (
                "clf",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="aucpr",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    train_and_save_model("xgboost", build_pipeline)


if __name__ == "__main__":
    main()
