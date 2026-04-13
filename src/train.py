"""
Distributed training script using PyTorch DDP.

Implements:
- PyTorch DistributedDataParallel (DDP) via torchrun
- Cosine annealing with linear warmup
- bf16 mixed precision (no GradScaler needed)
- Gradient accumulation with DDP no_sync
- Checkpoint save/resume
- TensorBoard + optional WandB logging
- Throughput and MFU tracking
"""

import argparse
import math
import os
import signal
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from typing import Optional

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .utils.distributed import (
    setup_distributed,
    cleanup_distributed,
    barrier,
    all_reduce_scalar,
)
from .utils.config import load_config
from .utils.logging import setup_logging, TensorBoardLogger
from .utils.recorder import RunRecorder
from .data import get_dataloaders
from .models.transformer_lm import TransformerLM
from .metrics import compute_perplexity, MetricsTracker, compute_accuracy_for_allreduce


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
):
    """Cosine annealing with linear warmup (Llama-style).

    Decays from peak LR to ``peak_lr * min_lr_ratio`` over training.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return current_step / max(1, num_warmup_steps)
        progress = (current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer,
    epoch: int,
    step: int,
    loss: float,
    checkpoint_dir: str,
    filename: Optional[str] = None,
    scheduler=None,
    global_step: Optional[int] = None,
):
    """Save a training checkpoint (call only from rank 0)."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    if filename is None:
        filename = f"checkpoint_epoch{epoch}_step{step}.pt"

    # Unwrap DDP to get the raw model state
    raw_model = model.module if isinstance(model, DDP) else model

    checkpoint = {
        "epoch": epoch,
        "step": step,
        "global_step": global_step,
        "model_state_dict": raw_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()

    path = os.path.join(checkpoint_dir, filename)
    torch.save(checkpoint, path)
    print(f"[INFO] Checkpoint saved: {path}")


def load_checkpoint(checkpoint_path: str, model: nn.Module, optimizer=None, scheduler=None):
    """Load a checkpoint into model (before DDP wrapping)."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    state_dict = checkpoint["model_state_dict"]
    # Strip 'module.' prefix if saved from DDP-wrapped model
    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k.removeprefix("module.")] = v
    model.load_state_dict(cleaned)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    print(f"[INFO] Loaded checkpoint: {checkpoint_path}")
    print(f"  - Epoch: {checkpoint.get('epoch', 'N/A')}, "
          f"Step: {checkpoint.get('step', 'N/A')}, "
          f"Loss: {checkpoint.get('loss', 0):.4f}")
    return checkpoint


# ---------------------------------------------------------------------------
# MFU estimation
# ---------------------------------------------------------------------------

def estimate_mfu(
    model: nn.Module,
    batch_size: int,
    seq_len: int,
    dt: float,
    world_size: int = 1,
    gpu_peak_tflops: float = 181.0,
) -> float:
    """Estimate Model FLOPs Utilization.

    Uses the standard approximation: 6 * N * B * T FLOPs per step
    (forward + backward ≈ 3x forward, forward ≈ 2*N*B*T).

    Args:
        gpu_peak_tflops: Theoretical bf16 peak of one GPU (L40S ≈ 181).
    """
    raw_model = model.module if isinstance(model, DDP) else model
    N = sum(p.numel() for p in raw_model.parameters())
    flops_per_step = 6 * N * batch_size * seq_len
    flops_per_sec = flops_per_step / max(dt, 1e-9)
    peak_flops = gpu_peak_tflops * 1e12 * world_size
    return flops_per_sec / peak_flops


# ---------------------------------------------------------------------------
# Spot instance interruption flag (set by SIGTERM handler)
# ---------------------------------------------------------------------------
_interrupted = False


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    train_dataloader,
    optimizer,
    scheduler,
    epoch: int,
    config,
    logger,
    tb_logger: TensorBoardLogger,
    rank: int,
    world_size: int,
    device: torch.device,
    amp_ctx,
    recorder: Optional[RunRecorder] = None,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    tracker = MetricsTracker()

    total_steps = len(train_dataloader)
    accum = getattr(config.training, "gradient_accumulation_steps", 1)
    start_time = time.time()

    # Accumulation buffers
    acc_loss = 0.0
    acc_correct = 0.0
    acc_total = 0.0

    for step, batch in enumerate(train_dataloader):
        # Update-based counters
        update_idx = step // accum
        updates_per_epoch = math.ceil(total_steps / accum)
        global_step = epoch * updates_per_epoch + update_idx

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        # Decide whether to sync gradients (only on last micro-step)
        is_last_micro = (step + 1) % accum == 0 or (step + 1) == total_steps
        ctx = nullcontext() if is_last_micro else model.no_sync()

        with ctx:
            with amp_ctx:
                logits, loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            scaled_loss = loss / accum
            scaled_loss.backward()

        # Accumulate metrics
        acc_loss += loss.item()
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        correct, total = compute_accuracy_for_allreduce(
            shift_logits, shift_labels, ignore_index=-100
        )
        acc_correct += correct
        acc_total += total

        if not is_last_micro:
            continue

        # --- Optimizer step ---
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        # Average metrics across accum steps, then across ranks
        avg_loss = all_reduce_scalar(acc_loss / accum, name=f"loss_e{epoch}_u{update_idx}")
        avg_correct = all_reduce_scalar(acc_correct, op="sum", name=f"correct_e{epoch}_u{update_idx}")
        avg_total = all_reduce_scalar(acc_total, op="sum", name=f"total_e{epoch}_u{update_idx}")
        avg_acc = avg_correct / avg_total if avg_total > 0 else 0.0

        tracker.update(avg_loss, accuracy=avg_acc)

        # Reset accumulators
        acc_loss = 0.0
        acc_correct = 0.0
        acc_total = 0.0

        # Logging
        update_num = update_idx + 1
        log_interval = getattr(config.training, "log_interval", 50)
        if update_num % log_interval == 0 and rank == 0:
            elapsed = time.time() - start_time
            ppl = compute_perplexity(avg_loss)
            lr = scheduler.get_last_lr()[0]
            ups = update_num / elapsed if elapsed > 0 else 0
            tokens_sec = (
                config.training.per_gpu_batch_size
                * config.model.max_seq_len
                * accum
                * world_size
                / (elapsed / update_num)
            )
            mfu = estimate_mfu(
                model,
                config.training.per_gpu_batch_size * accum,
                config.model.max_seq_len,
                elapsed / update_num,
                world_size,
            )

            logger.info(
                f"Epoch {epoch} | Update {update_num}/{updates_per_epoch} | "
                f"Loss: {avg_loss:.4f} | PPL: {ppl:.2f} | Acc: {avg_acc:.4f} | "
                f"LR: {lr:.6f} | tok/s: {tokens_sec:.0f} | MFU: {mfu:.2%}"
            )
            tb_logger.add_scalar("train/loss", avg_loss, global_step)
            tb_logger.add_scalar("train/perplexity", ppl, global_step)
            tb_logger.add_scalar("train/lr", lr, global_step)
            tb_logger.add_scalar("train/accuracy", avg_acc, global_step)
            tb_logger.add_scalar("train/tokens_per_sec", tokens_sec, global_step)
            tb_logger.add_scalar("train/mfu", mfu, global_step)

            if recorder is not None:
                recorder.log_train_step(
                    epoch=epoch,
                    update=update_num,
                    global_step=global_step,
                    lr=lr,
                    loss=avg_loss,
                    perplexity=ppl,
                    accuracy=avg_acc,
                    throughput=ups,
                )

        # Periodic checkpoint
        save_interval = getattr(config.training, "save_interval", 1000)
        if update_num % save_interval == 0 and rank == 0:
            save_checkpoint(
                model, optimizer, epoch, step, avg_loss,
                config.paths.checkpoint_dir,
                scheduler=scheduler,
                global_step=global_step,
            )

        # Spot interruption — emergency save and bail
        if _interrupted:
            if rank == 0:
                save_checkpoint(
                    model, optimizer, epoch, step, avg_loss,
                    config.paths.checkpoint_dir,
                    filename="emergency_checkpoint.pt",
                    scheduler=scheduler,
                    global_step=global_step,
                )
            break

    metrics = tracker.get_average_metrics()
    if rank == 0:
        logger.info(
            f"Epoch {epoch} done | Avg Loss: {metrics['loss']:.4f} | "
            f"Avg PPL: {metrics['perplexity']:.2f}"
        )
    return metrics["loss"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(
    model: nn.Module,
    val_dataloader,
    epoch: int,
    config,
    logger,
    tb_logger: TensorBoardLogger,
    rank: int,
    device: torch.device,
    amp_ctx,
    updates_per_epoch: int = 0,
) -> tuple:
    """Run validation. Returns (loss, metrics_dict)."""
    model.eval()
    tracker = MetricsTracker()

    with torch.no_grad():
        for step, batch in enumerate(val_dataloader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with amp_ctx:
                logits, loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

            avg_loss = all_reduce_scalar(loss.item(), name=f"val_loss_e{epoch}_s{step}")
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            correct, total = compute_accuracy_for_allreduce(
                shift_logits, shift_labels, ignore_index=-100
            )
            avg_correct = all_reduce_scalar(correct, op="sum", name=f"val_c_e{epoch}_s{step}")
            avg_total = all_reduce_scalar(total, op="sum", name=f"val_t_e{epoch}_s{step}")
            accuracy = avg_correct / avg_total if avg_total > 0 else 0.0
            tracker.update(avg_loss, accuracy=accuracy)

    metrics = tracker.get_average_metrics()

    if rank == 0:
        global_step = (epoch + 1) * max(updates_per_epoch, 1)
        logger.info(
            f"Val Epoch {epoch} | Loss: {metrics['loss']:.4f} | "
            f"PPL: {metrics['perplexity']:.2f} | "
            f"Acc: {metrics.get('accuracy', 0):.4f}"
        )
        tb_logger.add_scalar("val/loss", metrics["loss"], global_step)
        tb_logger.add_scalar("val/perplexity", metrics["perplexity"], global_step)
        if "accuracy" in metrics:
            tb_logger.add_scalar("val/accuracy", metrics["accuracy"], global_step)

    return metrics["loss"], metrics


# ---------------------------------------------------------------------------
# Main training driver
# ---------------------------------------------------------------------------

def run_training(
    config,
    rank: int,
    local_rank: int,
    world_size: int,
    device: torch.device,
    resume_checkpoint: Optional[str] = None,
    run_name: Optional[str] = None,
    output_dir: Optional[str] = None,
):
    """Core training loop with DDP."""

    logger = setup_logging(log_dir=config.paths.log_dir, rank=rank)

    logger.info(f"Rank {rank}/{world_size} on {device}")
    logger.info(f"Model: d={config.model.d_model}, L={config.model.n_layers}, "
                f"H={config.model.n_heads}, KV={config.model.get('n_kv_heads', config.model.n_heads)}")
    logger.info(f"Effective batch: {config.training.per_gpu_batch_size} * "
                f"{getattr(config.training, 'gradient_accumulation_steps', 1)} * "
                f"{world_size} = "
                f"{config.training.per_gpu_batch_size * getattr(config.training, 'gradient_accumulation_steps', 1) * world_size}")

    # TensorBoard & recorder (rank 0 only)
    tb_logger = TensorBoardLogger(config.paths.tensorboard_dir, rank)
    recorder = None
    try:
        out_dir = output_dir or os.path.join(config.paths.tensorboard_dir, "structured")
        recorder = RunRecorder(base_dir=out_dir, rank=rank, config=config, run_name=run_name)
        if rank == 0 and recorder.directory:
            logger.info(f"RunRecorder: {recorder.directory}")
    except Exception as e:
        if rank == 0:
            logger.warning(f"RunRecorder init failed: {e}")

    # Reproducibility
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Data
    logger.info("Loading data...")
    train_loader, val_loader = get_dataloaders(config)
    barrier()

    # Model
    logger.info("Creating model...")
    model = TransformerLM(
        vocab_size=config.model.vocab_size,
        d_model=config.model.d_model,
        n_heads=config.model.n_heads,
        n_kv_heads=config.model.get("n_kv_heads", config.model.n_heads),
        n_layers=config.model.n_layers,
        d_ff=config.model.d_ff,
        max_seq_len=config.model.max_seq_len,
        dropout=config.model.get("dropout", 0.0),
        bias=config.model.get("bias", False),
        gradient_checkpointing=getattr(config.training, "gradient_checkpointing", False),
    )
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {n_params:,} ({n_params / 1e6:.1f}M)")
    model = model.to(device)

    # Optional torch.compile
    if getattr(config.training, "compile", False) and hasattr(torch, "compile"):
        logger.info("Compiling model with torch.compile...")
        model = torch.compile(model)

    # DDP wrapping
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
        logger.info("Model wrapped with DDP")

    # Mixed precision context
    amp_dtype_str = getattr(config.training, "amp_dtype", "fp32").lower()
    if amp_dtype_str in ("bf16", "bfloat16") and torch.cuda.is_available():
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16)
        logger.info("Mixed precision: bf16")
    elif amp_dtype_str in ("fp16", "float16") and torch.cuda.is_available():
        amp_ctx = torch.autocast("cuda", dtype=torch.float16)
        logger.info("Mixed precision: fp16")
    else:
        amp_ctx = nullcontext()
        logger.info("Mixed precision: disabled")

    # Optimizer
    betas_cfg = getattr(config.training, "betas", [0.9, 0.95])
    betas = tuple(betas_cfg) if isinstance(betas_cfg, list) else (0.9, 0.95)
    opt_kwargs = {
        "lr": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "betas": betas,
    }
    # Fused AdamW on CUDA (PyTorch 2.0+)
    try:
        import inspect
        if "fused" in inspect.signature(AdamW.__init__).parameters and torch.cuda.is_available():
            opt_kwargs["fused"] = True
            logger.info("Using fused AdamW")
    except Exception:
        pass
    optimizer = AdamW(model.parameters(), **opt_kwargs)

    # Scheduler
    accum = getattr(config.training, "gradient_accumulation_steps", 1)
    updates_per_epoch = math.ceil(len(train_loader) / accum)
    total_updates = updates_per_epoch * config.training.epochs
    warmup = getattr(config.training, "warmup_steps", 2000)
    min_lr = getattr(config.training, "min_lr", config.training.learning_rate * 0.1)
    min_lr_ratio = min_lr / config.training.learning_rate

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup, total_updates, min_lr_ratio=min_lr_ratio
    )
    logger.info(f"Schedule: {total_updates} updates, {warmup} warmup, "
                f"cosine -> {min_lr_ratio:.1%} of peak")

    # Resume
    start_epoch = 0
    best_val_loss = float("inf")
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        raw = model.module if isinstance(model, DDP) else model
        ckpt = load_checkpoint(resume_checkpoint, raw, optimizer, scheduler)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("loss", float("inf"))
        logger.info(f"Resuming from epoch {start_epoch}")

    # WandB (optional)
    wandb_run = None
    if rank == 0:
        try:
            import wandb
            wandb_run = wandb.init(
                project="llama-bookcorpus",
                name=run_name or f"run_{datetime.now():%Y%m%d_%H%M%S}",
                config=config.to_dict(),
                resume="allow",
            )
            logger.info(f"WandB: {wandb_run.url}")
        except ImportError:
            pass
        except Exception as e:
            logger.warning(f"WandB init failed: {e}")

    # ---- SIGTERM handler for spot instance graceful shutdown ----
    global _interrupted

    def _sigterm_handler(signum, frame):
        global _interrupted
        _interrupted = True
        if rank == 0:
            logger.warning("SIGTERM received — saving emergency checkpoint...")

    signal.signal(signal.SIGTERM, _sigterm_handler)

    # ---- Training loop ----
    for epoch in range(start_epoch, config.training.epochs):
        logger.info(f"\n{'=' * 60}\nEpoch {epoch + 1}/{config.training.epochs}\n{'=' * 60}")

        # Shuffle distributed sampler
        sampler = getattr(train_loader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler,
            epoch, config, logger, tb_logger,
            rank, world_size, device, amp_ctx, recorder,
        )

        val_loss, val_metrics = validate(
            model, val_loader, epoch, config,
            logger, tb_logger, rank, device, amp_ctx,
            updates_per_epoch,
        )

        if rank == 0 and recorder is not None:
            gs = (epoch + 1) * updates_per_epoch
            recorder.log_val_epoch(
                epoch=epoch,
                global_step=gs,
                loss=val_loss,
                perplexity=val_metrics["perplexity"],
                accuracy=val_metrics.get("accuracy"),
            )

        # WandB epoch log
        if wandb_run is not None:
            import wandb
            wandb.log({
                "epoch": epoch,
                "train/epoch_loss": train_loss,
                "val/epoch_loss": val_loss,
                "val/epoch_ppl": val_metrics["perplexity"],
            })

        # Best model checkpoint
        if rank == 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch, len(train_loader),
                val_loss, config.paths.checkpoint_dir,
                filename="best_model.pt", scheduler=scheduler,
                global_step=(epoch + 1) * updates_per_epoch,
            )
            logger.info(f"New best model (val_loss={val_loss:.4f})")

        # Epoch checkpoint
        if rank == 0:
            save_checkpoint(
                model, optimizer, epoch, len(train_loader),
                train_loss, config.paths.checkpoint_dir,
                filename=f"checkpoint_epoch{epoch}.pt", scheduler=scheduler,
                global_step=(epoch + 1) * updates_per_epoch,
            )

        # Spot instance interruption check
        if _interrupted:
            if rank == 0:
                save_checkpoint(
                    model, optimizer, epoch, len(train_loader),
                    train_loss, config.paths.checkpoint_dir,
                    filename="emergency_checkpoint.pt", scheduler=scheduler,
                    global_step=(epoch + 1) * updates_per_epoch,
                )
                logger.warning("Emergency checkpoint saved. Exiting due to SIGTERM.")
            break

    # Final save
    if rank == 0:
        save_checkpoint(
            model, optimizer, config.training.epochs - 1,
            len(train_loader), val_loss if val_loss else train_loss,
            config.paths.checkpoint_dir,
            filename="final_model.pt", scheduler=scheduler,
            global_step=config.training.epochs * updates_per_epoch,
        )
        logger.info("Training complete!")

    # Cleanup
    tb_logger.close()
    if recorder:
        recorder.close()
    if wandb_run:
        import wandb
        wandb.finish()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Distributed Transformer Training (DDP)")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to resume from")
    parser.add_argument("--run_name", type=str, default=None, help="Run name for logging")
    parser.add_argument("--output_dir", type=str, default=None, help="Structured log output dir")
    args = parser.parse_args()

    config = load_config(args.config)
    rank, local_rank, world_size, device = setup_distributed()

    try:
        run_training(
            config, rank, local_rank, world_size, device,
            resume_checkpoint=args.resume,
            run_name=args.run_name,
            output_dir=args.output_dir,
        )
    except Exception as e:
        print(f"[ERROR] Rank {rank}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
