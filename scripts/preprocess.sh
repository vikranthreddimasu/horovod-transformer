#!/bin/bash
###############################################################################
# Data Preprocessing — runs on RunPod pod
#
# Downloads BookCorpus from HuggingFace and preprocesses it.
# Takes ~20-30 min on datacenter internet.
#
# Usage:
#   bash scripts/preprocess.sh
###############################################################################

set -euo pipefail

cd "$(dirname "$0")/.."

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$HF_HOME" data/preprocessed/v1

echo "=== Preprocessing BookCorpus ==="
echo "HF cache: $HF_HOME"
echo ""

python -u notebooks/00_data_preprocessing.py

echo ""
echo "=== Done! ==="
ls -lh data/preprocessed/v1/train/ | head -3
echo "..."
echo "Next: bash scripts/train.sh configs/config.yaml 4"
