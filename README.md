# AutoTab

AutoML for tabular data: give it a CSV and a target column, and it detects the problem type, preprocesses the data, compares several models and tunes the best candidates.

## Features
- Automatic column type detection (numeric, categorical, datetime, text)
- Automatic problem type detection (classification or regression)
- Dataset profiling: column types, missing values and class balance
- Preprocessing pipeline with scikit-learn `ColumnTransformer`, including date features (weekday, month, hour)
- Baseline model training with train/test split (stratified for classification)
- Model comparison with cross-validation (linear model, Random Forest, Gradient Boosting)
- Hyperparameter tuning with Optuna (reproducible, seeded)
- Experiment tracking with MLflow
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
  cli.py            # command line interface
scripts/
  make_sample.py    # generates data/sample.csv
tests/              # pytest tests
data/               # sample data
```

## Roadmap
- [x] Phase 1: profiling, preprocessing, baseline model, CLI, tests
- [x] Phase 2: model comparison, Optuna, MLflow
- [ ] Phase 3: SHAP explanations and LLM-generated report
- [ ] Phase 4: FastAPI, Docker and Streamlit
- [ ] Phase 5: CI with GitHub Actions

## Development notes
See [BUGS.md](BUGS.md) for bugs found during development and how they were fixed.