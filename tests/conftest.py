import subprocess
import sys
from pathlib import Path

MODEL_PATH = Path("models/model.joblib")
DATA_PATH = Path("data/sample.csv")

if not DATA_PATH.exists():
    subprocess.run([sys.executable, "scripts/make_sample.py"], check=True)

if not MODEL_PATH.exists():
    subprocess.run([sys.executable, "-m", "autotab.cli", "train", 
                    str(DATA_PATH), "--target", "fare"], check=True)