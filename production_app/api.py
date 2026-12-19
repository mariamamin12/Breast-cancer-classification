import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException

from production_app.config import (
    API_HOST,
    API_PORT,
    API_RELOAD,
    APP_NAME,
)
from production_app.model_service import load_model
from production_app.model_service import predict as predict_features
from production_app.schemas import (
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

app = FastAPI(title=APP_NAME)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        load_model()
    except (FileNotFoundError, RuntimeError, TypeError):
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(status="ok", model_loaded=True)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        pipeline = load_model()
    except (FileNotFoundError, RuntimeError, TypeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="The prediction model is unavailable.",
        ) from exc

    try:
        features = pd.DataFrame([request.model_dump(by_alias=True)])
        predicted_class = predict_features(pipeline, features)[0]
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="The prediction could not be completed.",
        ) from exc

    label = "benign" if predicted_class == 1 else "malignant"
    score = None
    if hasattr(pipeline, "predict_proba"):
        try:
            probabilities = pipeline.predict_proba(features)[0]
            class_index = list(pipeline.classes_).index(predicted_class)
            score = float(probabilities[class_index])
        except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
            score = None

    return PredictionResponse(
        predicted_class=predicted_class,
        label=label,
        score=score,
    )


if __name__ == "__main__":
    uvicorn.run(
        "production_app.api:app",
        host=API_HOST,
        port=API_PORT,
        reload=API_RELOAD,
    )
