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

```
git clone <repo-url>
cd ml-production-project
uv sync
cp .env.example .env
```

On Windows PowerShell use `copy .env.example .env`.

## Configuration
The settings are in `.env` (see `.env.example`):

| Name | Meaning |
|------|---------|
| MODEL_PATH | where the model is saved |
| LOG_LEVEL | logging level |
| ENVIRONMENT | environment name |
| TEST_SIZE | test split size |
| RANDOM_SEED | random seed |

## Run
Train and save the model:
```
uv run python run.py train
```

Predict with the saved model (uses the first row of the dataset as a sample):
```
uv run python run.py predict
```

If you run predict before train, the app logs that the model file is missing.

## Notebook
```
uv run jupyter lab
```
Then open `notebooks/01_exploration.ipynb`.

## Code quality
```
uv run ruff check .
uv run black .
uv run pre-commit install
uv run pre-commit run --all-files
```
