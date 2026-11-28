import argparse
from pathlib import Path

import joblib
import pandas as pd

from autotab.train import train_baseline

def main():
    parser = argparse.ArgumentParser(prog="autotaab", description="AutoML for tabular data")
    subparser = parser.add_subparsers(dest="command", required=True)

    train_parser = subparser.add_parser("train", help="Train a baseline model")
    train_parser.add_argument("data", help="Path to a CSV file")
    train_parser.add_argument("--target", required=True, help="Column to predict")
    train_parser.add_argument("--output", default="models/model.joblib",
help="Where to save the model")

    args = parser.parse_args()

    if args.command == "train":
        df = pd.read_csv(args.data)
        pipeline, metrics = train_baseline(df, args.target)

        print(f"Problem type: {metrics.pop('problem_type')}")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, output)
        print(f"Model saved to {output}")

if __name__ == "__main__":
    main()
