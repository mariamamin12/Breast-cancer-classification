import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.config import RANDOM_SEED, TEST_SIZE
from production_app.logging_config import get_logger

logger = get_logger(__name__)


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target

    logger.info("Loaded dataset with %d rows and %d features", X.shape[0], X.shape[1])

    return X, y


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    logger.info("Split data into %d train and %d test rows", len(X_train), len(X_test))

    return X_train, X_test, y_train, y_test
