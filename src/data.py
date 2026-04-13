"""
Data loading utilities for preprocessed datasets.

Loads preprocessed tokenized data from disk (created by notebooks/00_data_preprocessing.ipynb).
"""

import os
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from datasets import load_from_disk

from .utils.distributed import get_rank, get_world_size, print_once


class TextDataset(Dataset):
    """Dataset for tokenized text sequences stored as HuggingFace Arrow data."""

    def __init__(self, tokenized_data, max_length: int = 512):
        self.dataset = tokenized_data
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict:
        ex = self.dataset[idx]
        input_ids = torch.tensor(ex["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(ex["attention_mask"], dtype=torch.long)

        # Labels = input_ids with padding positions set to -100 (ignored by loss)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def load_preprocessed_data(data_dir: str = "data/preprocessed") -> Tuple[TextDataset, TextDataset]:
    """Load preprocessed train and validation datasets from disk."""
    data_path = Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Preprocessed data directory not found: {data_dir}\n"
            f"Run notebooks/00_data_preprocessing.ipynb (or scripts/preprocess.sh) first."
        )

    train_path = data_path / "train"
    val_path = data_path / "val"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Expected subdirectories train/ and val/ in {data_dir}\n"
            f"Run preprocessing first."
        )

    print_once(f"[INFO] Loading preprocessed data from: {data_dir}")

    train_data = load_from_disk(str(train_path))
    val_data = load_from_disk(str(val_path))

    print_once(f"[INFO] Train samples: {len(train_data):,}")
    print_once(f"[INFO] Val samples: {len(val_data):,}")

    # Read max_length from metadata if available
    metadata_path = data_path / "metadata.json"
    max_length = 512
    if metadata_path.exists():
        import json
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            max_length = metadata.get("max_seq_length", 512)

    return TextDataset(train_data, max_length), TextDataset(val_data, max_length)


def create_distributed_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create a DataLoader with DistributedSampler when running multi-GPU."""
    world_size = get_world_size()
    rank = get_rank()

    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        dl_shuffle = False
    else:
        sampler = None
        dl_shuffle = shuffle

    kwargs = {
        "batch_size": batch_size,
        "sampler": sampler,
        "shuffle": dl_shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": drop_last,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2

    return DataLoader(dataset, **kwargs)


def get_dataloaders(config) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders from configuration."""
    data_dir = getattr(config.data, "data_dir", "data/preprocessed")
    train_ds, val_ds = load_preprocessed_data(data_dir)

    train_dl = create_distributed_dataloader(
        train_ds,
        batch_size=config.training.per_gpu_batch_size,
        shuffle=True,
        num_workers=config.data.get("num_workers", 4),
        drop_last=True,
    )
    val_dl = create_distributed_dataloader(
        val_ds,
        batch_size=config.training.per_gpu_batch_size,
        shuffle=False,
        num_workers=config.data.get("num_workers", 4),
        drop_last=False,
    )

    print_once(f"[INFO] Train batches: {len(train_dl)}")
    print_once(f"[INFO] Val batches: {len(val_dl)}")
    print_once(f"[INFO] Global batch size: {config.training.per_gpu_batch_size * get_world_size()}")

    return train_dl, val_dl
