import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.config import RANDOM_SEED
from production_app.logging_config import get_logger
from production_app.preprocessing import get_scaler

logger = get_logger(__name__)


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", get_scaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    pipeline = build_pipeline()
    logger.info("Training started")
    pipeline.fit(X_train, y_train)
    logger.info("Training finished")
    return pipeline
