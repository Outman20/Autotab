# AutoTab

AutoML for tabular data: give it a CSV and a target column, and it detects the problem type, preprocesses the data and trains a baseline model.

## Features
- Automatic column type detection (numeric, categorical, datetime, text)
- Automatic problem type detection (classification or regression)
- Dataset profiling: column types, missing values and class balance
- Preprocessing pipeline with scikit-learn `ColumnTransformer`, including date features (weekday, month, hour)
- Baseline model training with train/test split (stratified for classification)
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
  cli.py            # command line interface
scripts/
  make_sample.py    # generates data/sample.csv
tests/              # pytest tests
data/               # sample data
```

## Roadmap
- [x] Phase 1: profiling, preprocessing, baseline model, CLI, tests
- [ ] Phase 2: model comparison, Optuna, MLflow
- [ ] Phase 3: SHAP explanations and LLM-generated report
- [ ] Phase 4: FastAPI, Docker and Streamlit
- [ ] Phase 5: CI with GitHub Actions

## Development notes
See [BUGS.md](BUGS.md) for bugs found during development and how they were fixed.