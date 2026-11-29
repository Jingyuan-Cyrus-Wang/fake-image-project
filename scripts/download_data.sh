#!/usr/bin/env bash
# Download all datasets into $DATA_ROOT/raw (default: data/raw) and print a summary.
#   bash scripts/download_data.sh full    # Colab: complete datasets (~17 GB)
#   bash scripts/download_data.sh smoke   # local: a few dozen files per class (~60 MB)
# Requires kaggle credentials (~/.kaggle/access_token). Hugging Face datasets are public.
set -euo pipefail
MODE="${1:-smoke}"
cd "$(dirname "$0")/.."
python -m src.data.download --mode "$MODE"
python -m src.data.summarize_data
