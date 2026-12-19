import pickle
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.config import MODEL_PATH
from production_app.logging_config import get_logger

logger = get_logger(__name__)


def save_model(pipeline: Pipeline) -> None:
    path = Path(MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Model saved to %s", path)


def load_model() -> Pipeline:
    path = Path(MODEL_PATH)
    if not path.exists():
        logger.error("Model artifact is missing")
        raise FileNotFoundError("Model artifact is unavailable")

    try:
        pipeline = joblib.load(path)
    except (
        OSError,
        EOFError,
        ImportError,
        AttributeError,
        TypeError,
        ValueError,
        KeyError,
        pickle.UnpicklingError,
    ) as exc:
        logger.error("Model artifact could not be loaded")
        raise RuntimeError("Model artifact is unavailable") from exc

    if not isinstance(pipeline, Pipeline):
        logger.error("Model artifact does not contain a sklearn pipeline")
        raise TypeError("Model artifact is unavailable")

    logger.info("Model loaded from %s", path)
    return pipeline


def predict(pipeline: Pipeline, features: pd.DataFrame) -> list[int]:
    expected = list(pipeline.feature_names_in_)
    if list(features.columns) != expected:
        logger.error("Invalid prediction input columns")
        raise ValueError("Prediction input does not match model features")

    predictions = pipeline.predict(features).tolist()
    logger.info("Predictions made: %s", predictions)
    return predictions
