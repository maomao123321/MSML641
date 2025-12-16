#!/usr/bin/env python
"""Train the lightweight DistilBERT improved model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.preprocess import PreprocessConfig, prepare_datasets
from src.eval.analysis import attach_predictions, hardest_examples
from src.eval.metrics import plot_confusion, plot_probability_hist
from src.models.distilbert_finetune import DistilBertConfig, train_distilbert

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "imdb"
REPORT_DIR = PROJECT_ROOT / "reports" / "distilbert"
MODEL_DIR = PROJECT_ROOT / "models" / "distilbert"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_processed(force_refresh: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_path = PROCESSED_PATH / "train.csv"
    dev_path = PROCESSED_PATH / "dev.csv"
    test_path = PROCESSED_PATH / "test.csv"

    if force_refresh or not train_path.exists():
        prepare_datasets(config=PreprocessConfig(), persist=True)

    return (
        pd.read_csv(train_path),
        pd.read_csv(dev_path),
        pd.read_csv(test_path),
    )


def evaluate_on_test(test_df: pd.DataFrame, model_path: Path, max_length: int = 256) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.to("cpu")
    model.eval()

    texts = test_df["clean_text"].tolist()
    all_probs = []

    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch_texts = texts[i : i + 32]
            inputs = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                padding=True,
            )
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
            all_probs.extend(probs.cpu().numpy().tolist())

    attached = attach_predictions(test_df, all_probs)
    accuracy = accuracy_score(attached["label"], attached["pred_label"])
    macro_f1 = f1_score(attached["label"], attached["pred_label"], average="macro")

    conf_path = plot_confusion(
        labels=attached["label"],
        preds=attached["pred_label"],
        title="DistilBERT Confusion Matrix (Test)",
        filename="distilbert_confusion.png",
    )
    hist_path = plot_probability_hist(
        probs=attached["pred_prob"],
        labels=attached["label"],
        filename="distilbert_prob_hist.png",
    )

    hardest = hardest_examples(attached, top_k=30)
    hardest.to_csv(REPORT_DIR / "hardest_samples.csv", index=False)

    summary = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "figures": {
            "confusion": str(conf_path.relative_to(PROJECT_ROOT)),
            "prob_hist": str(hist_path.relative_to(PROJECT_ROOT)),
        },
    }
    with (REPORT_DIR / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the improved DistilBERT model")
    parser.add_argument("--force_refresh", action="store_true", help="Regenerate processed data.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--freeze_encoder", action="store_true", help="Freeze encoder parameters.")
    parser.add_argument("--unfreeze_encoder", action="store_true", help="Leave encoder unfrozen.")
    args = parser.parse_args()

    train_df, dev_df, test_df = load_processed(force_refresh=args.force_refresh)

    freeze = True
    if args.unfreeze_encoder:
        freeze = False
    elif args.freeze_encoder:
        freeze = True

    config = DistilBertConfig(
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        freeze_encoder=freeze,
    )

    train_output = train_distilbert(train_df, dev_df, config=config)
    with (REPORT_DIR / "dev_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(train_output["metrics"], f, ensure_ascii=False, indent=2)

    evaluate_on_test(test_df, MODEL_DIR, max_length=config.max_length)
    print("✅ DistilBERT training and evaluation complete.")


if __name__ == "__main__":
    main()

