"""Evaluation metrics and visualization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

PLOTS_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class EvalResult:
    accuracy: float
    macro_f1: float
    roc_auc: float
    report: Dict[str, Dict[str, float]]


def compute_basic_metrics(labels: Iterable[int], probs: Iterable[float]) -> EvalResult:
    labels = np.array(list(labels))
    probs = np.array(list(probs))
    preds = (probs >= 0.5).astype(int)
    return EvalResult(
        accuracy=accuracy_score(labels, preds),
        macro_f1=f1_score(labels, preds, average="macro"),
        roc_auc=roc_auc_score(labels, probs),
        report=classification_report(labels, preds, output_dict=True),
    )


def plot_confusion(
    labels: Iterable[int],
    preds: Iterable[int],
    title: str,
    filename: str,
) -> Path:
    matrix = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=matrix)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    out_path = PLOTS_DIR / filename
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_probability_hist(
    probs: Iterable[float],
    labels: Iterable[int],
    filename: str,
    bins: int = 20,
) -> Path:
    probs = np.array(list(probs))
    labels = np.array(list(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(probs[labels == 0], color="tab:blue", label="Negative", ax=ax, bins=bins)
    sns.histplot(
        probs[labels == 1],
        color="tab:orange",
        label="Positive",
        ax=ax,
        bins=bins,
        alpha=0.6,
    )
    ax.set_xlabel("Probability of the positive class")
    ax.legend()
    plt.tight_layout()
    out_path = PLOTS_DIR / filename
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def aggregate_reports(reports: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert a classification_report dict into a DataFrame."""
    df = pd.DataFrame(reports).transpose()
    df.index.name = "label"
    return df.reset_index()


__all__ = [
    "EvalResult",
    "compute_basic_metrics",
    "plot_confusion",
    "plot_probability_hist",
    "aggregate_reports",
]

