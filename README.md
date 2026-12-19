# ML Production Project

A small classification project that goes from a notebook to a clean Python application.

## Goal
Train a model that predicts if a breast tumor is malignant or benign, save it, and use the saved model for predictions without retraining.

## Dataset
Breast Cancer Wisconsin dataset from scikit-learn (569 rows, 30 numeric features, no missing values).

## ML pipeline
Load data -> Inspect -> Split train/test -> Scale -> Fit model -> Evaluate -> Save pipeline -> Reload -> Predict

The scaler and the model are inside one scikit-learn Pipeline. The pipeline is fitted on the training data only, so there is no data leakage.

## Model choice
Logistic Regression. It is simple, fast and works well on this dataset.

## Folder structure
```
notebooks/01_exploration.ipynb   experiments and checks
production_app/config.py         settings from .env
production_app/logging_config.py logging setup
production_app/data.py           load data and split
production_app/preprocessing.py  scaler
production_app/training.py       build and fit the pipeline
production_app/evaluation.py     metrics
production_app/model_service.py  save, load and predict
production_app/main.py           runs the workflow
production_app/schemas.py        Pydantic API schemas
production_app/api.py            FastAPI application
run.py                           entry point
models/                          saved model
```

## Evaluation results
On the test set (20% of the data):

| Metric | Value |
|--------|-------|
| Accuracy | 0.9825 |
| Precision | 0.9861 |
| Recall | 0.9861 |
| F1 | 0.9861 |

## Setup
Prerequisites: Python 3.12+, git and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd ml-production-project
uv sync
cp .env.example .env
```

On Windows PowerShell use `copy .env.example .env`.

The repository does not commit the saved model artifact. Prepare it by running
the original training workflow:

```bash
uv run python run.py train
```

This creates `models/model.joblib` from the fitted scikit-learn pipeline.
The API loads this saved artifact; it does not train or refit the model.

## Configuration
The settings are in `.env` (see `.env.example`):

| Name | Meaning |
|------|---------|
| MODEL_PATH | where the model is saved |
| LOG_LEVEL | logging level |
| ENVIRONMENT | environment name |
| TEST_SIZE | test split size |
| RANDOM_SEED | random seed |
| APP_NAME | API application name |
| API_HOST | API listen host |
| API_PORT | API listen port |
| API_RELOAD | enable development reload |

## Run
Train and save the model:
```bash
uv run python run.py train
```

Predict with the saved model (uses the first row of the dataset as a sample):
```bash
uv run python run.py predict
```

If you run predict before train, the app logs that the model file is missing.

## Assignment 02 API
Assignment 02 adds Pydantic request/response schemas and a FastAPI application
to the existing Assignment 01 training and saved-model workflow.

Start the API from the repository root:
```bash
uv run python -m production_app.api
```

The API listens at `http://127.0.0.1:8000` by default. Open
`http://127.0.0.1:8000/docs` for the automatically generated Swagger UI.
Stop the API with `Ctrl+C`.

### API flow
1. A client sends JSON to `POST /predict`.
2. FastAPI validates the JSON with `PredictionRequest`.
3. The API creates one pandas row in the exact saved-model feature order.
4. `model_service.load_model()` loads the trusted `models/model.joblib` artifact.
5. The fitted pipeline performs preprocessing and inference.
6. The API returns the predicted class, readable label and optional probability
   score.

The API does not call `fit()` or train a model during requests.

### Health endpoint
`GET /health` checks whether the model artifact can be loaded.

Healthy response:
```json
{
  "status": "ok",
  "model_loaded": true
}
```

If the artifact is missing or cannot be loaded:
```json
{
  "status": "degraded",
  "model_loaded": false
}
```

### Prediction endpoint
`POST /predict` requires all 30 numeric features below. Feature names are
case-sensitive and must use the exact spacing shown.

| Mean features | Error features | Worst features |
|---|---|---|
| `mean radius` | `radius error` | `worst radius` |
| `mean texture` | `texture error` | `worst texture` |
| `mean perimeter` | `perimeter error` | `worst perimeter` |
| `mean area` | `area error` | `worst area` |
| `mean smoothness` | `smoothness error` | `worst smoothness` |
| `mean compactness` | `compactness error` | `worst compactness` |
| `mean concavity` | `concavity error` | `worst concavity` |
| `mean concave points` | `concave points error` | `worst concave points` |
| `mean symmetry` | `symmetry error` | `worst symmetry` |
| `mean fractal dimension` | `fractal dimension error` | `worst fractal dimension` |

Every value must be a JSON number, not a string or boolean, and must be finite
and non-negative. Pydantic returns HTTP 422 for missing fields, extra fields,
incorrect types, negative values, infinity or NaN.

Example request body:
```json
{
  "mean radius": 17.99,
  "mean texture": 10.38,
  "mean perimeter": 122.8,
  "mean area": 1001.0,
  "mean smoothness": 0.1184,
  "mean compactness": 0.2776,
  "mean concavity": 0.3001,
  "mean concave points": 0.1471,
  "mean symmetry": 0.2419,
  "mean fractal dimension": 0.07871,
  "radius error": 1.095,
  "texture error": 0.9053,
  "perimeter error": 8.589,
  "area error": 153.4,
  "smoothness error": 0.006399,
  "compactness error": 0.04904,
  "concavity error": 0.05373,
  "concave points error": 0.01587,
  "symmetry error": 0.03003,
  "fractal dimension error": 0.006193,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst compactness": 0.6656,
  "worst concavity": 0.7119,
  "worst concave points": 0.2654,
  "worst symmetry": 0.4601,
  "worst fractal dimension": 0.1189
}
```

Successful response:
```json
{
  "predicted_class": 0,
  "label": "malignant",
  "score": 0.9999999938818932
}
```

`predicted_class` follows the sklearn dataset target values: `0` is malignant
and `1` is benign. `score` is the model's probability for the predicted class
and is `null` when the loaded model does not support probability scores.

### Troubleshooting
- **`/health` reports degraded:** run `uv run python run.py train`, then
  restart the API.
- **HTTP 422:** inspect the response's `detail` array for the exact missing,
  extra or invalid field.
- **HTTP 503:** the model artifact is unavailable. Do not expose or inspect
  internal paths or stack traces from the client response.
- **HTTP 500:** the loaded artifact could not complete inference. Verify the
  artifact was created by the Assignment 01 training workflow.
- **Port already in use:** change `API_PORT` in `.env`, restart the API and
  use the new port.

## Notebook
```bash
uv run jupyter lab
```
Then open `notebooks/01_exploration.ipynb`.

## Code quality
```bash
uv run ruff check .
uv run black .
uv run pre-commit install
uv run pre-commit run --all-files
```
