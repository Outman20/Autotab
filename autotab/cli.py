import argparse
from pathlib import Path

import joblib
import pandas as pd

from autotab.compare import compare_models
from autotab.profiling import profile_dataset
from autotab.train import train_baseline
from autotab.tune import tune_random_forest
from autotab.tracking import log_ranking
from autotab.explain import feature_importance
from autotab.report import build_report, save_report
from autotab.summary import summarize_report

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

    compare_parser = subparser.add_parser("compare", help="Compare several models")
    compare_parser.add_argument("data", help="Path to a CSV file")
    compare_parser.add_argument("--target", required=True, help="Column to predict")
    compare_parser.add_argument("--cv", type=int, default=5,
                                help="Number of cross-validation folds")
    compare_parser.add_argument("--track", action="store_true",
                                help="Log results to MLflow")
    tune_parser = subparser.add_parser("tune", help="Tune Random Forest with Optuna")
    tune_parser.add_argument("data", help="Path to a CSV file")
    tune_parser.add_argument("--target", required=True, help="Column to predict")
    tune_parser.add_argument("--trials", type=int, default=20,
                             help="Number of Optuna trials")

    explain_parser = subparser.add_parser("explain", help="Show feature importance with SHAP")
    explain_parser.add_argument("data", help="Path to a CSV file")
    explain_parser.add_argument("--target", required=True, help="Column to predict")
    explain_parser.add_argument("--top", type=int, default=10, help="Number of top features to show")

    report_parser = subparser.add_parser("report", help="Generate a Markdown report")
    report_parser.add_argument("data", help ="Path to a CSV file")
    report_parser.add_argument("--target", required =True, help="Column to predict")
    report_parser.add_argument("--output", default="reports/report.md", help="Where to save the report")
    report_parser.add_argument("--summary", action="store_true", help="Add an AI summary with Ollama")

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

    elif args.command == "compare":
        df = pd.read_csv(args.data)
        ranking = compare_models(df, args.target, cv=args.cv)
        print(ranking.to_string(index=False, float_format="%.4f"))
        print(f"\nBest model: {ranking.loc[0, 'model']}")
        if args.track:
            log_ranking(ranking, args.data)
            print("Results logged to MLflow")

    elif args.command == "tune":
        df = pd.read_csv(args.data)
        params, score = tune_random_forest(df, args.target, n_trials=args.trials)
        print("Best parameters:")
        for name, value in params.items():
            print(f"  {name}: {value}")
        print(f"Best score: {score:.4f}")

    elif args.command == "explain":
        df = pd.read_csv(args.data)
        importance = feature_importance(df, args.target)
        print(importance.head(args.top).to_string(index=False))

    elif args.command == "report":
        df = pd.read_csv(args.data)
        text = build_report(df, args.target)
        if args.summary:
            print("Asking Ollama for a summary...")
            summary = summarize_report(text)
            if summary:
                text += "\n\n## AI summary (AI-generated, may contain errors)\n\n" + summary
            else:
                print("Ollama not available, skipping summary")
        save_report(text, args.output)
        print(f"Report saved to {args.output}")
if __name__ == "__main__":
    main()