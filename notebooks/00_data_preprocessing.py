#!/usr/bin/env python
# coding: utf-8

"""
BookCorpus Data Preprocessing Pipeline

Downloads, tokenizes, and packs the BookCorpus dataset into fixed-length
blocks suitable for causal language model training.

Output: data/preprocessed/v1/{train,val,tokenizer,metadata.json}

Usage:
    python notebooks/00_data_preprocessing.py
    # or via the wrapper:
    bash scripts/preprocess.sh
"""

# ================================================================
# 0. Imports and Configuration
# ================================================================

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
VALIDATION_SPLIT = 0.05       # 5% for validation
PACK_TO_MAX_LENGTH = True
MAX_SAMPLES = None            # Set to an int to subsample for testing

# Paths — output relative to project root
DATA_DIR = Path("data/preprocessed/v1")
DATA_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIR = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

# Optional: local parquet directory (set LOCAL_DATA_DIR env var or leave empty)
LOCAL_DATA_DIR = os.environ.get("LOCAL_DATA_DIR", "")

print(f"Cache directory: {CACHE_DIR}")
print(f"Output directory: {DATA_DIR}")


def hf_dataset_exists(path: Path) -> bool:
    """Return True if a HF dataset saved_to_disk exists at this path."""
    return (path / "dataset_info.json").exists()


# ================================================================
# 1. Load dataset
# ================================================================

local_files = sorted(glob.glob(f"{LOCAL_DATA_DIR}/train-*.parquet")) if LOCAL_DATA_DIR else []

if local_files:
    # Load from local parquet files (fast, no download)
    print(f"Loading BookCorpus from {len(local_files)} local parquet files...")
    try:
        import polars as pl
        df = pl.concat([pl.read_parquet(f) for f in local_files], how="vertical")
        dataset = Dataset.from_pandas(df.to_pandas(), preserve_index=False)
    except ImportError:
        import pandas as pd
        frames = [pd.read_parquet(f) for f in local_files]
        dataset = Dataset.from_pandas(pd.concat(frames, ignore_index=True))
    print(f"Loaded {len(dataset)} rows from local files")
else:
    # Download from HuggingFace Hub
    print(f"Downloading {DATASET_NAME} from HuggingFace Hub...")
    print("(This may take a while on first run)")
    hf_ds = load_dataset(DATASET_NAME, split="train", cache_dir=CACHE_DIR)
    dataset = hf_ds
    print(f"Downloaded {len(dataset)} samples")

if MAX_SAMPLES is not None:
    dataset = dataset.select(range(min(MAX_SAMPLES, len(dataset))))
    print(f"Using subset: {len(dataset)} samples")
else:
    print(f"Using full dataset: {len(dataset)} samples")


# ================================================================
# 2. Split dataset
# ================================================================

split_idx = int(len(dataset) * (1 - VALIDATION_SPLIT))
train_data = dataset.select(range(split_idx))
val_data = dataset.select(range(split_idx, len(dataset)))

print(f"\nTrain samples: {len(train_data)}")
print(f"Val samples:   {len(val_data)}")
print(f"Validation split: {VALIDATION_SPLIT * 100:.1f}%")


# ================================================================
# 3. Load tokenizer
# ================================================================

print("\nLoading GPT-2 tokenizer...")
tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", cache_dir=CACHE_DIR)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

# Sanity check
test_text = "Hello, this is a test sentence."
test_tokens = tokenizer(test_text, return_tensors="pt")
print(f"  Test: '{test_text}' -> {test_tokens['input_ids'][0].tolist()}")


# ================================================================
# 4. Tokenization (with caching)
# ================================================================

tokenized_train_path = DATA_DIR / "train_tokenized"
tokenized_val_path = DATA_DIR / "val_tokenized"


def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=False,
        padding=False,
        return_attention_mask=False,
        return_tensors=None,
    )


if hf_dataset_exists(tokenized_train_path) and hf_dataset_exists(tokenized_val_path):
    print("\nFound cached tokenized data — skipping tokenization")
    train_tokenized = load_from_disk(str(tokenized_train_path))
    val_tokenized = load_from_disk(str(tokenized_val_path))
else:
    print("\nRunning tokenization...")
    train_tokenized = train_data.map(
        tokenize_function,
        batched=True,
        remove_columns=train_data.column_names,
        num_proc=min(os.cpu_count() or 1, 8),
        desc="Tokenizing train",
    )
    val_tokenized = val_data.map(
        tokenize_function,
        batched=True,
        remove_columns=val_data.column_names,
        num_proc=min(os.cpu_count() or 1, 8),
        desc="Tokenizing val",
    )
    train_tokenized.save_to_disk(str(tokenized_train_path))
    val_tokenized.save_to_disk(str(tokenized_val_path))
    print("Tokenization saved.")

print(f"\nTrain tokenized: {len(train_tokenized)}")
print(f"Val tokenized:   {len(val_tokenized)}")


# ================================================================
# 5. Group into fixed-length blocks (token packing)
# ================================================================

grouped_train_path = DATA_DIR / "train_grouped"
grouped_val_path = DATA_DIR / "val_grouped"


def group_texts(examples):
    all_ids = list(itertools.chain.from_iterable(examples["input_ids"]))
    total_len = (len(all_ids) // MAX_SEQ_LENGTH) * MAX_SEQ_LENGTH
    all_ids = all_ids[:total_len]

    blocks = [all_ids[i : i + MAX_SEQ_LENGTH] for i in range(0, total_len, MAX_SEQ_LENGTH)]
    attention = [[1] * MAX_SEQ_LENGTH for _ in range(len(blocks))]
    labels = [b.copy() for b in blocks]

    return {
        "input_ids": blocks,
        "attention_mask": attention,
        "labels": labels,
    }


if hf_dataset_exists(grouped_train_path) and hf_dataset_exists(grouped_val_path):
    print("\nFound cached grouped blocks — skipping grouping")
    train_tokenized = load_from_disk(str(grouped_train_path))
    val_tokenized = load_from_disk(str(grouped_val_path))
else:
    print("\nGrouping into fixed-length blocks...")
    train_tokenized = train_tokenized.map(
        group_texts,
        batched=True,
        num_proc=min(os.cpu_count() or 1, 8),
        desc="Grouping train",
    )
    val_tokenized = val_tokenized.map(
        group_texts,
        batched=True,
        num_proc=min(os.cpu_count() or 1, 8),
        desc="Grouping val",
    )
    train_tokenized.save_to_disk(str(grouped_train_path))
    val_tokenized.save_to_disk(str(grouped_val_path))
    print("Grouped blocks saved.")

print(f"\nAfter grouping:")
print(f"  Train blocks: {len(train_tokenized)}")
print(f"  Val blocks:   {len(val_tokenized)}")


# ================================================================
# 6. Save final preprocessed data
# ================================================================

final_train_path = DATA_DIR / "train"
final_val_path = DATA_DIR / "val"

if hf_dataset_exists(final_train_path) and hf_dataset_exists(final_val_path):
    print("\nFinal preprocessed data already exists — skipping.")
else:
    print("\nSaving final preprocessed datasets...")
    train_tokenized.save_to_disk(str(final_train_path))
    val_tokenized.save_to_disk(str(final_val_path))
    tokenizer.save_pretrained(str(DATA_DIR / "tokenizer"))

    metadata = {
        "dataset_name": DATASET_NAME,
        "max_seq_length": MAX_SEQ_LENGTH,
        "validation_split": VALIDATION_SPLIT,
        "vocab_size": tokenizer.vocab_size,
        "train_samples": len(train_tokenized),
        "val_samples": len(val_tokenized),
        "pack_to_max_length": PACK_TO_MAX_LENGTH,
        "tokenizer_type": "gpt2",
    }
    with open(DATA_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("Final data and metadata saved.")

print("\n" + "=" * 60)
print("Data preprocessing complete!")
print("=" * 60)
