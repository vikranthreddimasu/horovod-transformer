"""
Text generation module for the Llama-style transformer language model.

Loads trained checkpoints and generates text from prompts.
"""

import argparse
import os
from typing import Optional, List

import torch
from transformers import GPT2TokenizerFast

from .utils.config import load_config
from .models.transformer_lm import TransformerLM


def load_model_for_generation(
    checkpoint_path: str,
    config_path: str,
    device: str = "cuda",
):
    """Load a trained model for text generation.

    Returns:
        Tuple of (model, tokenizer, config).
    """
    # Tokenizer
    print("[INFO] Loading tokenizer...")
    tokenizer_path = "data/preprocessed/tokenizer"
    if os.path.exists(tokenizer_path):
        tokenizer = GPT2TokenizerFast.from_pretrained(tokenizer_path)
        print(f"[INFO] Loaded tokenizer from: {tokenizer_path}")
    else:
        cache_dir = os.environ.get("HF_HOME", None)
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", cache_dir=cache_dir)
        print("[INFO] Loaded tokenizer from HuggingFace")
    tokenizer.pad_token = tokenizer.eos_token

    # Config
    config = load_config(config_path)

    # Model
    print("[INFO] Creating model...")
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
    )

    # Load checkpoint
    print(f"[INFO] Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    # Strip DDP 'module.' prefix if present
    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k.removeprefix("module.")] = v
    model.load_state_dict(cleaned)

    if "epoch" in checkpoint:
        print(f"[INFO] Checkpoint epoch: {checkpoint['epoch']}, "
              f"step: {checkpoint.get('step', 'N/A')}")

    model = model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model loaded: {n_params:,} parameters on {device}")

    return model, tokenizer, config


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    num_samples: int = 1,
    device: str = "cuda",
) -> List[str]:
    """Generate text from a prompt."""
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)

    print(f"\n[INFO] Prompt: {prompt}")
    print(f"[INFO] Generating {num_samples} sample(s)...")
    print("-" * 80)

    generated_texts = []
    for i in range(num_samples):
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        generated_texts.append(text)
        print(f"\n[Sample {i + 1}]")
        print(text)
        print("-" * 80)

    return generated_texts


def interactive_generation(model, tokenizer, config, device: str = "cuda"):
    """Interactive text generation loop."""
    print("\n" + "=" * 80)
    print("Interactive Text Generation")
    print("=" * 80)
    print("Enter a prompt. Type 'quit' to stop.")
    print("=" * 80 + "\n")

    gen = config.generation if hasattr(config, "generation") else None

    while True:
        prompt = input("\nPrompt: ").strip()
        if prompt.lower() in ("quit", "exit", "q"):
            break
        if not prompt:
            print("Please enter a non-empty prompt.")
            continue

        try:
            generate_text(
                model, tokenizer, prompt,
                max_new_tokens=getattr(gen, "max_new_tokens", 100),
                temperature=getattr(gen, "temperature", 0.8),
                top_k=getattr(gen, "top_k", 50),
                top_p=getattr(gen, "top_p", 0.9),
                repetition_penalty=getattr(gen, "repetition_penalty", 1.0),
                device=device,
            )
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as e:
            print(f"[ERROR] {e}")


def main():
    parser = argparse.ArgumentParser(description="Generate text with trained Transformer LM")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, tokenizer, config = load_model_for_generation(
        args.checkpoint, args.config, args.device
    )

    if args.interactive:
        interactive_generation(model, tokenizer, config, args.device)
    else:
        if args.prompt is None:
            print("[ERROR] Provide --prompt or use --interactive")
            return
        texts = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            num_samples=args.num_samples,
            device=args.device,
        )
        if args.output:
            with open(args.output, "w") as f:
                f.write(f"Prompt: {args.prompt}\n{'=' * 80}\n\n")
                for i, text in enumerate(texts):
                    f.write(f"Sample {i + 1}:\n{text}\n\n{'-' * 80}\n\n")
            print(f"\n[INFO] Saved to: {args.output}")


if __name__ == "__main__":
    main()
