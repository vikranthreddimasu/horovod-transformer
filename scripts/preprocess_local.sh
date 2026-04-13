#!/bin/bash
###############################################################################
# Local Preprocessing (run on Mac BEFORE creating RunPod pod)
#
# This is CPU-only work — no GPU needed. Saves ~$2 of pod billing.
# Takes ~30-60 min on M5 Pro.
#
# Usage:
#   bash scripts/preprocess_local.sh
#
###############################################################################

set -euo pipefail

echo "=========================================="
echo "Local Data Preprocessing (Mac)"
echo "=========================================="
echo ""
echo "This downloads BookCorpus and preprocesses it locally."
echo "No GPU required — pure CPU tokenization."
echo ""

# Check Python deps
python3 -c "import transformers, datasets" 2>/dev/null || {
    echo "[INFO] Installing required packages..."
    pip3 install transformers tokenizers datasets pyarrow tqdm -q
}

# Run preprocessing
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"

echo "Starting preprocessing..."
echo "Output: data/preprocessed/v1/"
echo ""

python3 notebooks/00_data_preprocessing.py

echo ""
echo "=========================================="
echo "Done! Data ready at: data/preprocessed/v1/"
echo "=========================================="
echo ""
echo "Final data to upload to RunPod:"
du -sh data/preprocessed/v1/train/ data/preprocessed/v1/val/ data/preprocessed/v1/tokenizer/ data/preprocessed/v1/metadata.json 2>/dev/null || true
echo ""
echo "Next: create RunPod pod, then run:"
echo "  bash scripts/upload_to_pod.sh <POD_IP>"
