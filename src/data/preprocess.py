"""IMDB data preprocessing and dataset construction utilities."""

from __future__ import annotations

import html
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "imdb"


@dataclass
class PreprocessConfig:
    """Configuration governing text cleaning and dataset splits."""

    lowercase: bool = True
    strip_html: bool = True
    keep_punctuation: bool = False
    remove_brackets: bool = True
    min_length: int = 5
    dev_ratio: float = 0.1
    random_state: int = 42
    remove_stopwords: bool = False
    stopwords: Iterable[str] | None = None


def basic_clean(text: str, config: PreprocessConfig) -> str:
    """Apply basic cleaning steps according to the configuration."""
    original = text

    if config.strip_html:
        text = html.unescape(text)
        text = re.sub(r"<.*?>", " ", text)

    if config.remove_brackets:
        text = re.sub(r"\[[^\]]*\]", " ", text)

    if not config.keep_punctuation:
        text = re.sub(r"[^a-zA-Z0-9\s']", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    if config.lowercase:
        text = text.lower()

    if config.remove_stopwords and config.stopwords:
        pattern = r"\b(" + "|".join(map(re.escape, config.stopwords)) + r")\b"
        text = re.sub(pattern, " ", text)
        text = re.sub(r"\s+", " ", text).strip()

    if len(text) < config.min_length:
        # Fall back to the original text if cleaning removes too much content.
        return original.strip()

    return text


def load_imdb_dataset(sample_ratio: float | None = None) -> DatasetDict:
    """Load the HuggingFace IMDB dataset with optional downsampling."""
    dataset = load_dataset("imdb")
    if sample_ratio is None or sample_ratio >= 1.0:
        return dataset

    def _sample(split: Dataset) -> Dataset:
        count = int(len(split) * sample_ratio)
        rng = np.random.default_rng(42)
        indices = rng.choice(len(split), count, replace=False)
        return split.select(indices)

    return DatasetDict({name: _sample(split) for name, split in dataset.items()})


def train_dev_split(
    dataset: Dataset,
    config: PreprocessConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the original training split into train/dev data frames."""
    df = dataset.to_pandas()
    train_df, dev_df = train_test_split(
        df,
        test_size=config.dev_ratio,
        random_state=config.random_state,
        stratify=df["label"],
    )
    return train_df.reset_index(drop=True), dev_df.reset_index(drop=True)


def apply_cleaning(df: pd.DataFrame, config: PreprocessConfig) -> pd.DataFrame:
    """Clean text at the DataFrame level and record modification flags."""
    cleaned_texts: List[str] = []
    is_modified: List[bool] = []

    for text in df["text"].tolist():
        cleaned = basic_clean(text, config)
        cleaned_texts.append(cleaned)
        is_modified.append(cleaned != text)

    df = df.copy()
    df["clean_text"] = cleaned_texts
    df["modified"] = is_modified
    return df


def save_processed(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame) -> None:
    """Persist processed data frames as CSV files for later training."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    dev.to_csv(PROCESSED_DIR / "dev.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)


def prepare_datasets(
    sample_ratio: float | None = None,
    config: PreprocessConfig | None = None,
    persist: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """End-to-end helper for loading, cleaning, splitting, and saving data."""
    if config is None:
        config = PreprocessConfig()

    dataset = load_imdb_dataset(sample_ratio=sample_ratio)
    train_df, dev_df = train_dev_split(dataset["train"], config)
    test_df = dataset["test"].to_pandas()

    train_df = apply_cleaning(train_df, config)
    dev_df = apply_cleaning(dev_df, config)
    test_df = apply_cleaning(test_df, config)

    if persist:
        save_processed(train_df, dev_df, test_df)

    return train_df, dev_df, test_df


def sample_noise_subset(df: pd.DataFrame, sample_size: int = 200, seed: int = 1337) -> pd.DataFrame:
    """Sample modified texts for qualitative noise analysis."""
    rng = random.Random(seed)
    noisy = df[df["modified"]]
    if noisy.empty:
        return pd.DataFrame(columns=df.columns)

    sample_size = min(sample_size, len(noisy))
    indices = rng.sample(range(len(noisy)), sample_size)
    return noisy.iloc[indices].reset_index(drop=True)


__all__ = [
    "PreprocessConfig",
    "prepare_datasets",
    "sample_noise_subset",
    "load_imdb_dataset",
    "apply_cleaning",
]

