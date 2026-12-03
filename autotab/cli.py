import argparse
from pathlib import Path

import joblib
import pandas as pd

from autotab.profiling import profile_dataset
from autotab.train import train_baseline


def print_profile(profile: dict) -> None:
    """Print a dataset profile in a readable way."""
    print(f"Rows: {profile['rows']}")
    print("Columns:")
    for col, info in profile['columns'].items():
        print(f"  {col:<15} {info['type']:<12} nulls: {info['nulls']}")

    if 'problem_type' in profile:
        print(f"Problem type: {profile['problem_type']}")
    if 'class_counts' in profile:
        print("Class counts:")
        for label, count in profile['class_counts'].items():
            print(f"  {label}: {count}")


def main():
    parser = argparse.ArgumentParser(prog="autotab", description="AutoML for tabular data")
    subparser = parser.add_subparsers(dest="command", required=True)

    train_parser = subparser.add_parser("train", help="Train a baseline model")
    train_parser.add_argument("data", help="Path to a CSV file")
    train_parser.add_argument("--target", required=True, help="Column to predict")
    train_parser.add_argument("--output", default="models/model.joblib",
                              help="Where to save the model")

    profile_parser = subparser.add_parser("profile", help="Summarize a dataset")
    profile_parser.add_argument("data", help="Path to a CSV file")
    profile_parser.add_argument("--target", help="Column to predict (optional)")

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

    elif args.command == "profile":
        df = pd.read_csv(args.data)
        print_profile(profile_dataset(df, args.target))


if __name__ == "__main__":
    main()