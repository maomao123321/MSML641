"""Helper functions for error analysis and data-centric experiments."""

from __future__ import annotations

from typing import Iterable, List

import pandas as pd


def attach_predictions(
    df: pd.DataFrame,
    probs: Iterable[float],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Combine prediction probabilities with labels and mark correctness."""
    probs = list(probs)
    preds = [int(p >= threshold) for p in probs]
    result = df.copy()
    result["pred_prob"] = probs
    result["pred_label"] = preds
    result["correct"] = result["pred_label"] == result["label"]
    return result


def hardest_examples(df: pd.DataFrame, top_k: int = 20) -> pd.DataFrame:
    """Return the least confident or misclassified samples."""
    df = df.copy()
    df["margin"] = (df["pred_prob"] - 0.5).abs()
    errors = df[~df["correct"]]
    if len(errors) < top_k:
        uncertain = df.sort_values("margin").head(top_k)
        return uncertain
    return errors.sort_values("margin").head(top_k)


def subset_by_length(df: pd.DataFrame, bins: List[int]) -> pd.DataFrame:
    """Bucket samples by text length to inspect performance by segment."""
    lengths = df["clean_text"].str.split().apply(len)
    result = df.copy()
    result["length"] = lengths
    labels = [f"[0,{bins[0]})"] + [
        f"[{bins[i]},{bins[i+1]})" for i in range(len(bins) - 1)
    ]
    labels.append(f"[{bins[-1]},+)")
    result["length_bucket"] = pd.cut(
        lengths, bins=[0] + bins + [1e9], labels=labels, right=False
    )
    return result


__all__ = ["attach_predictions", "hardest_examples", "subset_by_length"]

