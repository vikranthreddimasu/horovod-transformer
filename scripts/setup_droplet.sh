#!/bin/bash
###############################################################################
# RunPod Pod Quick Setup
#
# Verifies PyTorch version (RTX 5090 needs >= 2.8), installs deps.
#
# Usage:
#   cd /workspace/horovod-transformer
#   bash scripts/setup_droplet.sh
###############################################################################

set -euo pipefail

echo "=== Setup ==="

# Verify GPUs
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
echo "GPUs: $GPU_COUNT"

# Check PyTorch version — RTX 5090 (Blackwell) requires >= 2.8
TORCH_VERSION=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "none")
echo "PyTorch: $TORCH_VERSION"

TORCH_MAJOR=$(echo "$TORCH_VERSION" | cut -d. -f1)
TORCH_MINOR=$(echo "$TORCH_VERSION" | cut -d. -f2)

if [ "$TORCH_VERSION" = "none" ] || [ "$TORCH_MAJOR" -lt 2 ] || { [ "$TORCH_MAJOR" -eq 2 ] && [ "$TORCH_MINOR" -lt 8 ]; }; then
    echo ""
    echo "[!] PyTorch $TORCH_VERSION is too old for RTX 5090 (need >= 2.8)"
    echo "[!] Upgrading PyTorch..."
    pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu124 -q
    echo "Upgraded to: $(python -c 'import torch; print(torch.__version__)')"
fi

# Verify CUDA works
python -c "
import torch
print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.device_count()} GPUs')
assert torch.cuda.is_available(), 'CUDA not available!'
for i in range(torch.cuda.device_count()):
    print(f'  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory // 1024**3}GB)')
"

# Install project deps
echo "Installing deps..."
pip install -q transformers tokenizers datasets pyyaml tensorboard wandb tqdm polars pyarrow 2>/dev/null

mkdir -p checkpoints logs runs

echo ""
echo "=== Ready! ==="
echo "Run: bash scripts/train.sh configs/config.yaml $GPU_COUNT"
