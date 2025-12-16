#!/usr/bin/env python
"""Train the TF-IDF + Logistic Regression baseline model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.preprocess import PreprocessConfig, prepare_datasets
from src.eval.analysis import attach_predictions, hardest_examples
from src.eval.metrics import (
    aggregate_reports,
    compute_basic_metrics,
    plot_confusion,
    plot_probability_hist,
)
from src.models.baseline_lr import BaselineConfig, persist_model, train_and_eval

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "imdb"
REPORT_DIR = PROJECT_ROOT / "reports" / "baseline"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_or_prepare_data(force_refresh: bool = False, sample_ratio: float | None = None):
    train_path = PROCESSED_PATH / "train.csv"
    dev_path = PROCESSED_PATH / "dev.csv"
    test_path = PROCESSED_PATH / "test.csv"

    if force_refresh or not train_path.exists():
        prepare_datasets(
            sample_ratio=sample_ratio,
            config=PreprocessConfig(),
            persist=True,
        )

    train_df = pd.read_csv(train_path)
    dev_df = pd.read_csv(dev_path)
    test_df = pd.read_csv(test_path)
    return train_df, dev_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the baseline model")
    parser.add_argument("--force_refresh", action="store_true", help="Regenerate processed data.")
    parser.add_argument(
        "--sample_ratio",
        type=float,
        default=None,
        help="Optional: subsample the train/dev splits (0-1) for quick experiments.",
    )
    parser.add_argument("--max_features", type=int, default=30_000)
    parser.add_argument("--ngram_max", type=int, default=2)
    args = parser.parse_args()

    train_df, dev_df, test_df = load_or_prepare_data(
        force_refresh=args.force_refresh,
        sample_ratio=args.sample_ratio,
    )

    config = BaselineConfig(
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
    )

    result = train_and_eval(train_df, dev_df, config=config)
    pipeline = result["model"]
    metrics = result["metrics"]
    dev_outputs = result["dev_outputs"]

    persist_model(pipeline, metrics)

    # Test-set evaluation
    probs = pipeline.predict_proba(test_df["clean_text"])[:, 1]
    preds = pipeline.predict(test_df["clean_text"])
    test_metrics = compute_basic_metrics(test_df["label"], probs)

    conf_path = plot_confusion(
        labels=test_df["label"],
        preds=preds,
        title="Baseline Confusion Matrix (Test)",
        filename="baseline_confusion.png",
    )
    hist_path = plot_probability_hist(
        probs=probs,
        labels=test_df["label"],
        filename="baseline_prob_hist.png",
    )

    summary = {
        "dev": metrics["dev"],
        "train": metrics["train"],
        "test": {
            "accuracy": test_metrics.accuracy,
            "macro_f1": test_metrics.macro_f1,
            "roc_auc": test_metrics.roc_auc,
        },
        "reports": {
            "dev": dev_outputs["report"],
            "test": test_metrics.report,
        },
        "figures": {
            "confusion": str(conf_path.relative_to(PROJECT_ROOT)),
            "prob_hist": str(hist_path.relative_to(PROJECT_ROOT)),
        },
    }

    with (REPORT_DIR / "baseline_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    agg_df = aggregate_reports(test_metrics.report)
    agg_df.to_csv(REPORT_DIR / "test_classification_report.csv", index=False)

    attached = attach_predictions(test_df, probs)
    hardest = hardest_examples(attached, top_k=30)
    hardest.to_csv(REPORT_DIR / "hardest_samples.csv", index=False)

    print("✅ Baseline training and evaluation complete.")


if __name__ == "__main__":
    main()

