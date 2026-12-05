AutoML for tabular data: give it a CSV and a target column, and it detects the problem type, preprocesses the data, compares several models, tunes the best candidates, explains which features matter and writes a report. It can be used from the command line, a REST API or a web app.

## Features
- Automatic column type detection (numeric, categorical, datetime, text)
- Automatic problem type detection (classification or regression)
- Dataset profiling: column types, missing values and class balance
- Preprocessing pipeline with scikit-learn `ColumnTransformer`, including date features (weekday, month, hour)
- Baseline model training with train/test split (stratified for classification)
- Model comparison with cross-validation (linear model, Random Forest, Gradient Boosting)
- Hyperparameter tuning with Optuna (reproducible, seeded)
- Experiment tracking with MLflow
- Model explanations with SHAP (feature importance)
- Automatic Markdown report: dataset profile, model ranking and SHAP importance
- Optional AI summary of the report with a local LLM (Ollama)
- REST API with FastAPI (`/health`, `/predict`)
- Web app with Streamlit
- Docker image for the API
- Metrics: accuracy and F1 for classification; MAE, RMSE and R² for regression
- Command line interface
- Tests with pytest

## Installation
```bash
git clone https://github.com/Outman20/Autotab.git
cd Autotab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Generate the sample dataset (200 synthetic taxi trips):
```bash
python scripts/make_sample.py
```

Profile a dataset:
```bash
python -m autotab.cli profile data/sample.csv --target fare
```
```
Rows: 200
Columns:
  distance        numeric      nulls: 5
  passengers      categorical  nulls: 0
  fare            numeric      nulls: 0
  date            datetime     nulls: 0
Problem type: regression
```

Train a baseline model:
```bash
python -m autotab.cli train data/sample.csv --target fare
```
```
Problem type: regression
mae: 1.8381
rmse: 2.8017
r2: 0.9153
Model saved to models/model.joblib
```

Compare models with 5-fold cross-validation:
```bash
python -m autotab.cli compare data/sample.csv --target fare
```
```
            model   rmse     r2
linear_regression 2.1123 0.9549
    random_forest 2.3677 0.9431
gradient_boosting 2.4648 0.9366

Best model: linear_regression
```

Tune a Random Forest with Optuna:
```bash
python -m autotab.cli tune data/sample.csv --target fare --trials 20
```

Explain which features matter most (mean absolute SHAP value, in target units):
```bash
python -m autotab.cli explain data/sample.csv --target fare --top 5
```
```
                  feature  importance
        numeric__distance    8.516901
categorical__passengers_1    0.228689
categorical__passengers_2    0.160962
      datetime__date_hour    0.127614
     datetime__date_month    0.119418
```

Generate a full Markdown report (saved to `reports/report.md`):
```bash
python -m autotab.cli report data/sample.csv --target fare
```

## AI summary (optional)
Add `--summary` to append a plain-language summary written by a local LLM:
```bash
python -m autotab.cli report data/sample.csv --target fare --summary
```
It requires [Ollama](https://ollama.com/download) running locally with the `llama3.2` model:
```bash
ollama pull llama3.2
```
If Ollama is not available, the report is still generated without the summary.
The summary is AI-generated and may contain errors: the tables in the report are the source of truth.

## REST API
The API serves the model saved by `train`, so train it first:
```bash
python -m autotab.cli train data/sample.csv --target fare
uvicorn autotab.api:app --reload
```
Open http://127.0.0.1:8000/docs for the interactive documentation.

Example request:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '[{"distance": 5, "passengers": 2, "date": "2024-03-01 14:00"}]'
```
```json
{"predictions": [11.847]}
```

## Web app
```bash
streamlit run app.py
```
Upload a CSV, pick the column to predict and click **Run analysis** to see the dataset profile, the model ranking and a SHAP feature importance chart.

## Docker
Build and run the API in a container (train the model first, it is copied into the image):
```bash
docker build -t autotab-api .
docker run -p 8000:8000 autotab-api
```
Then open http://127.0.0.1:8000/docs.

## Experiment tracking
Add `--track` to log each model of a comparison to MLflow:
```bash
python -m autotab.cli compare data/sample.csv --target fare --track
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then open http://127.0.0.1:5000 and select the `autotab` experiment.

## Running tests
```bash
python -m pytest
```

## Project structure
```
autotab/
  profiling.py      # column/problem type detection and dataset profile
  preprocessing.py  # automatic preprocessing pipeline
  train.py          # baseline model training and metrics
  models.py         # candidate models per problem type
  compare.py        # cross-validated model comparison
  tune.py           # Optuna hyperparameter search
  tracking.py       # MLflow logging
  explain.py        # SHAP feature importance
  report.py         # Markdown report
  summary.py        # optional LLM summary with Ollama
  api.py            # FastAPI app
  cli.py            # command line interface
app.py              # Streamlit web app
Dockerfile          # container for the API
scripts/
  make_sample.py    # generates data/sample.csv
  make_taxi_sample.py  # samples NYC taxi data to data/taxi_sample.csv
tests/              # pytest tests
.github/workflows/  # CI with GitHub Actions
data/               # sample data
```

## Real-data example: NYC taxi fares

AutoTab was tested on 5,000 trips sampled from the NYC Yellow Taxi dataset (January 2025, 3.5M trips), predicting `fare_amount`. Only features known before the trip were kept, to avoid data leakage. See `scripts/make_taxi_sample.py`.

| Model | RMSE | R² |
|---|---|---|
| Gradient Boosting | 4.78 | 0.905 |
| Random Forest | 5.04 | 0.895 |
| Linear Regression | 6.01 | 0.843 |

SHAP shows that `trip_distance` drives the prediction, followed by pickup hour and the pickup/dropoff zones, which matches how taxi fares work.

Known limitation: location IDs are detected as numeric, although they are zone codes and should be treated as categorical.

## Roadmap
- [x] Phase 1: profiling, preprocessing, baseline model, CLI, tests
- [x] Phase 2: model comparison, Optuna, MLflow
- [x] Phase 3: SHAP explanations and LLM-generated report
- [x] Phase 4: FastAPI, Docker and Streamlit
- [x] Phase 5: CI with GitHub Actions

## Development notes
See [BUGS.md](BUGS.md) for bugs found during development and how they were fixed.