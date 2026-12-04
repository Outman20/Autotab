from pathlib import Path

import pandas as pd

from autotab.compare import compare_models
from autotab.explain import feature_importance
from autotab.profiling import profile_dataset

def build_report(df: pd.DataFrame, target: str, top: int = 10) -> str:
    """Build a Markdown report with profile, model ranking and SHAP importance."""
    profile = profile_dataset(df, target)
    ranking = compare_models(df, target)
    importance = feature_importance(df, target).head(top)

    best = ranking.iloc[0]['model']
    lines = [
        f"# Autotab report: {target}",
        "",
        "## Dataset",
        f"- Rows: {profile['rows']}",
        f"- Problem type: {profile.get('problem_type', 'unknown')}",
        "",
        "| Column | Type | Nulls |",
        "|--------|------|-------|",
    ]
    for col, info in profile['columns'].items():
        lines.append(f"| {col} | {info['type']} | {info['nulls']} |")

    lines += [
        "",
        "## Model comparison",
        "```",
        ranking.to_string(index=False),
        "```",
        f"Best model: **{best}**",
        "",
        "## Feature importance (SHAP)",
        "```",
        importance.to_string(index=False),
        "```",
    ]
    return "\n".join(lines)

def save_report(text: str, path: str = "reports/report.md") -> None:
    """Write the report to a file, creating the folder if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding ="utf-8")