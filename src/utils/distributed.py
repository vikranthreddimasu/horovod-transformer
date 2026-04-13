"""
Distributed training utilities using PyTorch DDP.

Provides helpers for:
- Process group initialization (NCCL backend) via torchrun
- Rank-aware operations (logging, saving, etc.)
- GPU device setup
- Tensor reduction across ranks
"""

import os
from typing import Optional, Tuple

import torch
import torch.distributed as dist


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    """
    Initialize PyTorch distributed training from torchrun environment variables.

    When launched via ``torchrun --nproc_per_node=N``, the env vars RANK,
    LOCAL_RANK, and WORLD_SIZE are set automatically. If they are absent
    (e.g. single-GPU debugging), we fall back to single-process mode.

    Returns:
        Tuple of (rank, local_rank, world_size, device).
    """
    if "RANK" not in os.environ:
        # Single-process fallback (no torchrun)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        return 0, 0, 1, device

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl")

    if rank == 0:
        print(f"[INFO] Distributed training initialized:")
        print(f"  - World size: {world_size}")
        print(f"  - Backend: nccl")
        if torch.cuda.is_available():
            print(f"  - GPU: {torch.cuda.get_device_name(local_rank)}")
            print(f"  - GPUs per node: {torch.cuda.device_count()}")

    return rank, local_rank, world_size, device


def cleanup_distributed():
    """Destroy the process group if initialized."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: Optional[int] = None) -> bool:
    """Check if current process is rank 0."""
    if rank is not None:
        return rank == 0
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def print_once(message: str, rank: Optional[int] = None):
    """Print a message only from rank 0."""
    if is_main_process(rank):
        print(message, flush=True)


def barrier():
    """Synchronization barrier across all ranks."""
    if dist.is_initialized():
        dist.barrier()


def get_rank() -> int:
    """Return global rank (0 if not distributed)."""
    return dist.get_rank() if dist.is_initialized() else 0


def get_world_size() -> int:
    """Return world size (1 if not distributed)."""
    return dist.get_world_size() if dist.is_initialized() else 1


def get_local_rank() -> int:
    """Return local rank from env (0 if not distributed)."""
    return int(os.environ.get("LOCAL_RANK", 0))


def reduce_tensor(tensor: torch.Tensor, op: str = "avg") -> torch.Tensor:
    """
    All-reduce a tensor across all ranks.

    Args:
        tensor: Tensor to reduce (modified in-place).
        op: ``'avg'`` to average, ``'sum'`` to sum.

    Returns:
        The reduced tensor.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor

    tensor = tensor.clone()
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    if op == "avg":
        tensor /= dist.get_world_size()
    return tensor


def all_reduce_scalar(value: float, op: str = "avg", name: str = "metric") -> float:
    """
    All-reduce a single scalar across all ranks.

    Args:
        value: Scalar to reduce.
        op: ``'avg'`` or ``'sum'``.
        name: Unused, kept for API compat with old metric_average().

    Returns:
        Reduced scalar.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return value

    tensor = torch.tensor(value, dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    if op == "avg":
        tensor /= dist.get_world_size()
    return tensor.item()


# Backward-compatible alias used by existing call sites
metric_average = all_reduce_scalar
