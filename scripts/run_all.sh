#!/bin/bash
###############################################################################
# FULL PIPELINE — Setup + Preprocess + Train
#
# Run this single script on a fresh RunPod pod. It does everything.
#
# Usage:
#   cd /workspace/horovod-transformer
#   bash scripts/run_all.sh
#
# Budget: $12 on 4x RTX 5090 spot
#   Setup:        ~2 min   ($0.09)
#   Preprocessing: ~30 min  ($1.28)
#   Training:     ~3.5 hrs ($8.96)
#   Total:        ~$10.33, leaving ~$1.67 margin
#
# If spot instance gets interrupted:
#   bash scripts/train.sh configs/config.yaml 4 --resume checkpoints/emergency_checkpoint.pt
###############################################################################

set -euo pipefail

NGPUS=$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 1)
START_TIME=$(date +%s)

echo "========================================================"
echo "  FULL PIPELINE — 4x RTX 5090 Spot"
echo "  Budget: \$12 | GPUs: $NGPUS"
echo "  Started: $(date)"
echo "========================================================"
echo ""

# ---- Phase 1: Setup (~2 min) ----
echo ">>> Phase 1/3: Setup"
bash scripts/setup_droplet.sh
echo ""

# ---- Phase 2: Preprocess (~30 min) ----
echo ">>> Phase 2/3: Preprocessing"
if [ -f "data/preprocessed/v1/train/dataset_info.json" ]; then
    echo "Preprocessed data already exists — skipping!"
else
    bash scripts/preprocess.sh
fi
PREP_TIME=$(( $(date +%s) - START_TIME ))
echo "Setup + preprocessing took: $(( PREP_TIME / 60 )) min"
echo ""

# ---- Phase 3: Train (~3.5 hrs) ----
echo ">>> Phase 3/3: Training ($NGPUS GPUs)"
echo ""
bash scripts/train.sh configs/config.yaml "$NGPUS"

TOTAL_TIME=$(( $(date +%s) - START_TIME ))
echo ""
echo "========================================================"
echo "  DONE! Total time: $(( TOTAL_TIME / 3600 ))h $(( (TOTAL_TIME % 3600) / 60 ))m"
echo "  Estimated cost: ~\$$(python3 -c "print(f'{$TOTAL_TIME / 3600 * 0.64 * $NGPUS:.2f}')")"
echo "========================================================"
