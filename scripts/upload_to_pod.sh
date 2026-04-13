#!/bin/bash
###############################################################################
# Upload preprocessed data + code to RunPod pod
#
# Usage:
#   bash scripts/upload_to_pod.sh <POD_SSH>
#
# Example:
#   bash scripts/upload_to_pod.sh root@209.x.x.x -p 22222
#   bash scripts/upload_to_pod.sh ssh root@<pod-ip> -i ~/.ssh/id_ed25519 -p <port>
#
# RunPod SSH format is usually:
#   ssh root@<ip> -p <port> -i <key>
#
# This uploads ONLY what's needed (code + final preprocessed data).
# Intermediate tokenization caches are NOT uploaded.
###############################################################################

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/upload_to_pod.sh <user@host> [-p port] [-i keyfile]"
    echo ""
    echo "Example: bash scripts/upload_to_pod.sh root@123.45.67.89 -p 22222"
    exit 1
fi

# Parse SSH target and extra args
SSH_TARGET="$1"
shift
SSH_ARGS="$@"

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE_DIR="/workspace/horovod-transformer"

echo "=========================================="
echo "Uploading to RunPod"
echo "=========================================="
echo "Local:  $PROJECT_DIR"
echo "Remote: $SSH_TARGET:$REMOTE_DIR"
echo ""

# Create remote directory
ssh $SSH_ARGS "$SSH_TARGET" "mkdir -p $REMOTE_DIR/data/preprocessed/v1"

# Upload code (small, fast)
echo "[1/3] Uploading code..."
rsync -az --progress \
    --exclude '.git' \
    --exclude 'data/' \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude '.DS_Store' \
    --exclude 'id_*' \
    --exclude 'venv/' \
    --exclude 'wandb/' \
    --exclude 'notebooks/data/' \
    -e "ssh $SSH_ARGS" \
    "$PROJECT_DIR/" "$SSH_TARGET:$REMOTE_DIR/"

# Upload final preprocessed data (only train + val + tokenizer + metadata)
echo ""
echo "[2/3] Uploading preprocessed training data..."
for subdir in train val tokenizer; do
    if [ -d "$PROJECT_DIR/data/preprocessed/v1/$subdir" ]; then
        echo "  Uploading $subdir/..."
        rsync -az --progress \
            -e "ssh $SSH_ARGS" \
            "$PROJECT_DIR/data/preprocessed/v1/$subdir/" \
            "$SSH_TARGET:$REMOTE_DIR/data/preprocessed/v1/$subdir/"
    fi
done

# Upload metadata
if [ -f "$PROJECT_DIR/data/preprocessed/v1/metadata.json" ]; then
    echo "  Uploading metadata.json..."
    rsync -az \
        -e "ssh $SSH_ARGS" \
        "$PROJECT_DIR/data/preprocessed/v1/metadata.json" \
        "$SSH_TARGET:$REMOTE_DIR/data/preprocessed/v1/"
fi

echo ""
echo "[3/3] Verifying upload..."
ssh $SSH_ARGS "$SSH_TARGET" "cd $REMOTE_DIR && ls -la data/preprocessed/v1/ && echo '' && echo 'Files ready.'"

echo ""
echo "=========================================="
echo "Upload complete!"
echo "=========================================="
echo ""
echo "Now SSH into the pod and run:"
echo "  cd $REMOTE_DIR"
echo "  bash scripts/setup_droplet.sh"
echo "  bash scripts/train.sh configs/config.yaml 4"
