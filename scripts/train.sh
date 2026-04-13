#!/bin/bash
###############################################################################
# Training Launcher — PyTorch DDP via torchrun
#
# Usage:
#   bash scripts/train.sh                              # auto-detect GPUs
#   bash scripts/train.sh configs/config.yaml          # custom config
#   bash scripts/train.sh configs/config.yaml 4        # force 4 GPUs
#   bash scripts/train.sh configs/config.yaml 4 --resume checkpoints/emergency_checkpoint.pt
###############################################################################

set -euo pipefail

CONFIG=${1:-configs/config.yaml}
NGPUS=${2:-$(nvidia-smi --list-gpus 2>/dev/null | wc -l || echo 1)}
shift 2 2>/dev/null || true

echo "=== Training: $NGPUS GPUs, config=$CONFIG ==="

export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=0
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_DEBUG=WARN
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_CUDNN_V8_API_ENABLED=1

mkdir -p checkpoints logs runs

torchrun \
    --standalone \
    --nproc_per_node="$NGPUS" \
    -m src.train \
    --config "$CONFIG" \
    "$@"

echo "=== Training finished (exit: $?) ==="
