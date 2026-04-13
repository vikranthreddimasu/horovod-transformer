#!/usr/bin/env python
# coding: utf-8

"""
BookCorpus Data Preprocessing — Disk-Efficient Version

Downloads, tokenizes, and packs BookCorpus into fixed-length blocks.
Does NOT save intermediate files — only the final train/val splits.

Output: data/preprocessed/v1/{train, val, tokenizer, metadata.json}
"""

import os
import sys
import glob
import json
import itertools
from pathlib import Path

from datasets import Dataset, load_dataset, load_from_disk
from transformers import GPT2TokenizerFast

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Config ---
DATASET_NAME = "lucadiliello/bookcorpusopen"
MAX_SEQ_LENGTH = 512
VALIDATION_SPLIT = 0.05
MAX_SAMPLES = None

DATA_DIR = Path("data/preprocessed/v1")
DATA_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
LOCAL_DATA_DIR = os.environ.get("LOCAL_DATA_DIR", "")

# Force datasets cache to /workspace to avoid container disk quota issues
os.environ["HF_DATASETS_CACHE"] = os.path.join(CACHE_DIR, "datasets")

print(f"Cache directory: {CACHE_DIR}")
print(f"Output directory: {DATA_DIR}")


def hf_dataset_exists(path: Path) -> bool:
    return (path / "dataset_info.json").exists()


# ================================================================
# Check if final data already exists
# ================================================================
final_train_path = DATA_DIR / "train"
final_val_path = DATA_DIR / "val"

if hf_dataset_exists(final_train_path) and hf_dataset_exists(final_val_path):
    print("\nFinal preprocessed data already exists — skipping everything.")
    train_final = load_from_disk(str(final_train_path))
    val_final = load_from_disk(str(final_val_path))
    print(f"  Train blocks: {len(train_final)}")
    print(f"  Val blocks:   {len(val_final)}")
    sys.exit(0)

# ================================================================
# 1. Load dataset
# ================================================================
local_files = sorted(glob.glob(f"{LOCAL_DATA_DIR}/train-*.parquet")) if LOCAL_DATA_DIR else []

if local_files:
    print(f"Loading from {len(local_files)} local parquet files...")
    try:
        import polars as pl
        df = pl.concat([pl.read_parquet(f) for f in local_files], how="vertical")
        dataset = Dataset.from_pandas(df.to_pandas(), preserve_index=False)
    except ImportError:
        import pandas as pd
        frames = [pd.read_parquet(f) for f in local_files]
        dataset = Dataset.from_pandas(pd.concat(frames, ignore_index=True))
else:
    print(f"Downloading {DATASET_NAME} from HuggingFace...")
    dataset = load_dataset(DATASET_NAME, split="train", cache_dir=CACHE_DIR)

if MAX_SAMPLES is not None:
    dataset = dataset.select(range(min(MAX_SAMPLES, len(dataset))))

print(f"Using full dataset: {len(dataset)} samples")

# ================================================================
# 2. Split
# ================================================================
split_idx = int(len(dataset) * (1 - VALIDATION_SPLIT))
train_data = dataset.select(range(split_idx))
val_data = dataset.select(range(split_idx, len(dataset)))
print(f"Train samples: {len(train_data)}")
print(f"Val samples:   {len(val_data)}")

# ================================================================
# 3. Tokenizer
# ================================================================
print("\nLoading GPT-2 tokenizer...")
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", cache_dir=CACHE_DIR)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

# ================================================================
# 4. Tokenize + group in one pass (no intermediate saves)
# ================================================================

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=False,
        padding=False,
        return_attention_mask=False,
        return_tensors=None,
    )


def group_texts(examples):
    all_ids = list(itertools.chain.from_iterable(examples["input_ids"]))
    total_len = (len(all_ids) // MAX_SEQ_LENGTH) * MAX_SEQ_LENGTH
    all_ids = all_ids[:total_len]
    blocks = [all_ids[i : i + MAX_SEQ_LENGTH] for i in range(0, total_len, MAX_SEQ_LENGTH)]
    attention = [[1] * MAX_SEQ_LENGTH for _ in range(len(blocks))]
    labels = [b.copy() for b in blocks]
    return {"input_ids": blocks, "attention_mask": attention, "labels": labels}


print("\nProcessing train split (tokenize + group)...")
train_processed = train_data.map(
    tokenize_function, batched=True,
    remove_columns=train_data.column_names,
    keep_in_memory=True,
    desc="Tokenizing train",
)
train_processed = train_processed.map(
    group_texts, batched=True,
    keep_in_memory=True,
    desc="Grouping train",
)

print(f"\nProcessing val split (tokenize + group)...")
val_processed = val_data.map(
    tokenize_function, batched=True,
    remove_columns=val_data.column_names,
    keep_in_memory=True,
    desc="Tokenizing val",
)
val_processed = val_processed.map(
    group_texts, batched=True,
    keep_in_memory=True,
    desc="Grouping val",
)

print(f"\nAfter grouping:")
print(f"  Train blocks: {len(train_processed)}")
print(f"  Val blocks:   {len(val_processed)}")

# ================================================================
# 5. Save ONLY final data (no intermediates)
# ================================================================
print("\nSaving final datasets...")
train_processed.save_to_disk(str(final_train_path))
val_processed.save_to_disk(str(final_val_path))
tokenizer.save_pretrained(str(DATA_DIR / "tokenizer"))

metadata = {
    "dataset_name": DATASET_NAME,
    "max_seq_length": MAX_SEQ_LENGTH,
    "validation_split": VALIDATION_SPLIT,
    "vocab_size": tokenizer.vocab_size,
    "train_samples": len(train_processed),
    "val_samples": len(val_processed),
    "pack_to_max_length": True,
    "tokenizer_type": "gpt2",
}
with open(DATA_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 60)
print("Preprocessing complete!")
print("=" * 60)
