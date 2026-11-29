# AutoTab

AutoML for tabular data: give it a CSV and a target column, and it detects the problem type, preprocesses the data and trains a baseline model.

## Features
- Automatic column type detection (numeric, categorical, datetime, text)
- Automatic problem type detection (classification or regression)
- Preprocessing pipeline with scikit-learn `ColumnTransformer`
- Baseline model training with train/test split and metrics
- Command line interface
- Tests with pytest

## Installation
git clone https://github.com/Outman20/Autotab.git
cd Autotab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Usage
python -m autotab.cli train data/sample.csv --target fare

Example output:
Problem type: regression
mae: 0.1240
Model saved to models/model.joblib

## Running tests
python -m pytest

## Project structure
autotab/
  profiling.py      # column and problem type detection
  preprocessing.py  # automatic preprocessing pipeline
  train.py          # baseline model training
  cli.py            # command line interface
tests/              # pytest tests
data/               # sample data

## Roadmap
- [x] Phase 1: profiling, preprocessing, baseline model, CLI, tests
- [ ] Phase 2: model comparison, Optuna, MLflow
- [ ] Phase 3: SHAP explanations and LLM-generated report
- [ ] Phase 4: FastAPI, Docker and Streamlit
- [ ] Phase 5: CI with GitHub Actions

## Development notes
See [BUGS.md](BUGS.md) for bugs found during development and how they were fixed.