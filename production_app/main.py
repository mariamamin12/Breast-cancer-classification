from production_app.data import load_data, split_data
from production_app.evaluation import evaluate_model
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import load_model, predict, save_model
from production_app.training import train_model

setup_logging()
logger = get_logger(__name__)


def run_training() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    pipeline = train_model(X_train, y_train)
    evaluate_model(pipeline, X_test, y_test)
    save_model(pipeline)


def run_prediction() -> None:
    X, _ = load_data()
    sample = X.iloc[[0]]
    try:
        pipeline = load_model()
        result = predict(pipeline, sample)
    except FileNotFoundError:
        logger.error("Prediction failed because the model is missing")
        return
    label = "benign" if result[0] == 1 else "malignant"
    logger.info("Sample prediction: %s", label)
