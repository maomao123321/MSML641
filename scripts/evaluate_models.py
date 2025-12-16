#!/usr/bin/env python
"""Aggregate evaluation metrics for baseline and improved models."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_REPORT = PROJECT_ROOT / "reports" / "baseline" / "baseline_summary.json"
DISTILBERT_DEV = PROJECT_ROOT / "reports" / "distilbert" / "dev_metrics.json"
DISTILBERT_TEST = PROJECT_ROOT / "reports" / "distilbert" / "test_metrics.json"
OUTPUT_DIR = PROJECT_ROOT / "reports"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    baseline = load_json(BASELINE_REPORT)
    distilbert_dev = load_json(DISTILBERT_DEV)
    distilbert_test = load_json(DISTILBERT_TEST)

    records = [
        {
            "model": "Baseline TF-IDF + LR",
            "split": "train",
            "accuracy": baseline["train"]["accuracy"],
            "macro_f1": baseline["train"]["macro_f1"],
            "roc_auc": baseline["test"]["roc_auc"],
        },
        {
            "model": "Baseline TF-IDF + LR",
            "split": "dev",
            "accuracy": baseline["dev"]["accuracy"],
            "macro_f1": baseline["dev"]["macro_f1"],
            "roc_auc": baseline["test"]["roc_auc"],
        },
        {
            "model": "Baseline TF-IDF + LR",
            "split": "test",
            "accuracy": baseline["test"]["accuracy"],
            "macro_f1": baseline["test"]["macro_f1"],
            "roc_auc": baseline["test"]["roc_auc"],
        },
        {
            "model": "DistilBERT (freezed encoder)",
            "split": "dev",
            "accuracy": distilbert_dev["eval_accuracy"],
            "macro_f1": distilbert_dev["eval_macro_f1"],
            "roc_auc": None,
        },
        {
            "model": "DistilBERT (freezed encoder)",
            "split": "test",
            "accuracy": distilbert_test["accuracy"],
            "macro_f1": distilbert_test["macro_f1"],
            "roc_auc": None,
        },
    ]

    df = pd.DataFrame.from_records(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUTPUT_DIR / "model_comparison.csv"
    df.to_csv(out_csv, index=False)
    print(f"✅ Model comparison table saved to: {out_csv}")


if __name__ == "__main__":
    main()

