#!/usr/bin/env python
"""Download the IMDB dataset and persist it to data/raw and data/processed.

Usage examples:
    python scripts/download_imdb.py --cache_only
    python scripts/download_imdb.py --export_csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import DatasetDict, load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "imdb"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "imdb"


def download_imdb(cache_only: bool = False) -> DatasetDict:
    """Load the HuggingFace IMDB dataset and return a DatasetDict."""
    print("🔄 Loading the IMDB dataset from HuggingFace...")
    dataset = load_dataset("imdb")
    print(dataset)

    if cache_only:
        print("✅ Dataset cached in the default HuggingFace directory.")
        return dataset

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, split in dataset.items():
        out_path = RAW_DIR / f"{split_name}.jsonl"
        print(f"💾 Exporting {split_name} -> {out_path}")
        with out_path.open("w", encoding="utf-8") as f:
            for item in split:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("✅ JSONL export finished.")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and export the IMDB dataset")
    parser.add_argument(
        "--cache_only",
        action="store_true",
        help="Download to the HuggingFace cache only without exporting local files.",
    )
    parser.add_argument(
        "--export_csv",
        action="store_true",
        help="Also export CSV files for quick inspection.",
    )
    args = parser.parse_args()

    dataset = download_imdb(cache_only=args.cache_only)

    if args.export_csv and not args.cache_only:
        for split_name, split in dataset.items():
            csv_path = PROCESSED_DIR / f"{split_name}.csv"
            print(f"📄 Writing CSV: {csv_path}")
            split.to_pandas().to_csv(csv_path, index=False)

    print("🎉 Done.")


if __name__ == "__main__":
    main()

