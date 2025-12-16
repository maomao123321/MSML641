#!/bin/bash
set -e

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== Step 1: Download data ==="
python "$ROOT_DIR/scripts/download_imdb.py"

echo "=== Step 2: Train baseline ==="
python "$ROOT_DIR/scripts/train_baseline.py"

echo "=== Step 3: Train DistilBERT ==="
python "$ROOT_DIR/scripts/train_improved.py" --freeze_encoder

echo "=== Step 4: Run aggregate evaluation ==="
python "$ROOT_DIR/scripts/evaluate_models.py"

echo "🎉 Pipeline finished."

