"""
Llama-style Transformer Language Model (decoder-only).

Modern architecture incorporating techniques from Llama, Mistral, and PaLM:
- Rotary Position Embeddings (RoPE)
- RMSNorm (pre-norm)
- SwiGLU feed-forward network
- Grouped Query Attention (GQA)
- No bias in linear layers
- Weight tying between embeddings and lm_head
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


# ---------------------------------------------------------------------------
# Rotary Position Embeddings
# ---------------------------------------------------------------------------

def precompute_rope_freqs(dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    """Precompute the complex-valued RoPE frequency tensor.

    Returns:
        Complex tensor of shape ``(max_seq_len, dim // 2)``.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, freqs)            # (seq, dim//2)
    return torch.polar(torch.ones_like(angles), angles)  # complex64


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors.

    Args:
        xq: Query tensor ``(batch, seq, n_heads, head_dim)``.
        xk: Key tensor ``(batch, seq, n_kv_heads, head_dim)``.
        freqs_cis: Precomputed complex freqs ``(seq, head_dim // 2)``.
    """
    # Reshape to pairs of floats and view as complex
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # Broadcast freqs: (1, seq, 1, head_dim//2)
    freqs = freqs_cis[None, :xq.size(1), None, :]

    xq_out = torch.view_as_real(xq_complex * freqs).flatten(-2)
    xk_out = torch.view_as_real(xk_complex * freqs).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


# ---------------------------------------------------------------------------
# Grouped Query Attention
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    """Multi-head attention with optional Grouped Query Attention (GQA).

    When ``n_kv_heads < n_heads``, KV heads are shared across groups of
    query heads (Ainslie et al., 2023). Falls back to standard MHA when
    ``n_kv_heads == n_heads``.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.0,
        bias: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads      # repetitions per KV head
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=bias)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=bias)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=bias)

        self.attn_dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Input ``(batch, seq_len, d_model)``.
            freqs_cis: RoPE complex freqs ``(max_seq_len, head_dim // 2)``.
        """
        bsz, seq_len, _ = x.shape

        # Project
        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        # Apply RoPE to Q and K
        q, k = apply_rotary_emb(q, k, freqs_cis)

        # Expand KV heads to match Q heads for GQA
        if self.n_rep > 1:
            k = k.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(
                bsz, seq_len, self.n_heads, self.head_dim
            )
            v = v.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(
                bsz, seq_len, self.n_heads, self.head_dim
            )

        # Transpose to (batch, heads, seq, head_dim) for SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention (auto-dispatches to FlashAttention2)
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )

        # Reshape back
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.wo(out)


# ---------------------------------------------------------------------------
# SwiGLU Feed-Forward Network
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network (Shazeer, 2020).

    ``output = W_down( silu(W_gate(x)) * W_up(x) )``
    """

    def __init__(self, d_model: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Pre-norm transformer decoder block with GQA and SwiGLU."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.attention = GroupedQueryAttention(d_model, n_heads, n_kv_heads, dropout, bias)
        self.feed_forward = SwiGLUFFN(d_model, d_ff, bias)
        self.norm1 = RMSNorm(d_model, eps=norm_eps)
        self.norm2 = RMSNorm(d_model, eps=norm_eps)
        self.resid_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x = x + self.resid_dropout(self.attention(self.norm1(x), freqs_cis))
        x = x + self.resid_dropout(self.feed_forward(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class TransformerLM(nn.Module):
    """Llama-style decoder-only transformer for causal language modelling.

    Incorporates RoPE, RMSNorm, SwiGLU, GQA, and weight tying.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 768,
        n_heads: int = 12,
        n_kv_heads: int = 4,
        n_layers: int = 12,
        d_ff: int = 2560,
        max_seq_len: int = 512,
        dropout: float = 0.0,
        bias: bool = False,
        norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.gradient_checkpointing = gradient_checkpointing
        self.head_dim = d_model // n_heads

        # Token embeddings (no scaling applied)
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, n_kv_heads, d_ff, dropout, bias, norm_eps)
            for _ in range(n_layers)
        ])

        # Final norm
        self.norm_f = RMSNorm(d_model, eps=norm_eps)

        # Output projection (weight-tied with embedding)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

        # Precompute RoPE frequencies
        freqs_cis = precompute_rope_freqs(self.head_dim, max_seq_len, theta=rope_theta)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        # Initialize weights
        self.apply(self._init_weights)
        # Scaled init for residual projections (GPT-2 / Llama convention)
        self._scaled_residual_init()

    # ------------------------------------------------------------------
    # Weight initialization
    # ------------------------------------------------------------------

    def _init_weights(self, module: nn.Module):
        """Standard normal init for linear and embedding layers."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scaled_residual_init(self):
        """Scale output projections of attention and FFN by 1/sqrt(2*n_layers).

        This prevents residual-stream variance from growing with depth
        (Radford et al., 2019; Touvron et al., 2023).
        """
        scale = 0.02 / math.sqrt(2 * self.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attention.wo.weight, mean=0.0, std=scale)
            nn.init.normal_(block.feed_forward.w_down.weight, mean=0.0, std=scale)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            input_ids: Token IDs ``(batch, seq_len)``.
            attention_mask: Unused (kept for API compat). Padding is handled
                via ``ignore_index=-100`` in the loss.
            labels: Target IDs ``(batch, seq_len)`` for loss computation.

        Returns:
            ``(logits, loss)`` where loss is ``None`` if labels not provided.
        """
        _, seq_len = input_ids.shape

        x = self.token_embedding(input_ids)

        freqs_cis = self.freqs_cis[:seq_len]

        if self.gradient_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint
            for block in self.blocks:
                x = checkpoint(block, x, freqs_cis, use_reentrant=False)
        else:
            for block in self.blocks:
                x = block(x, freqs_cis)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return logits, loss

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive text generation.

        Args:
            input_ids: Prompt token IDs ``(batch, seq_len)``.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_k: Keep only top-k tokens.
            top_p: Nucleus sampling threshold.
            repetition_penalty: Penalise already-generated tokens (> 1.0).
            eos_token_id: Stop on this token.

        Returns:
            Full sequence ``(batch, seq_len + generated)``.
        """
        self.eval()

        for _ in range(max_new_tokens):
            # Crop to max_seq_len
            ctx = input_ids[:, -self.max_seq_len:]
            logits, _ = self.forward(ctx)
            next_logits = logits[:, -1, :]

            # Repetition penalty
            if repetition_penalty != 1.0:
                for token_id in set(input_ids[0].tolist()):
                    if next_logits[0, token_id] > 0:
                        next_logits[0, token_id] /= repetition_penalty
                    else:
                        next_logits[0, token_id] *= repetition_penalty

            # Temperature
            next_logits = next_logits / max(temperature, 1e-8)

            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, -1:]] = float("-inf")

            # Top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                indices_to_remove = remove.scatter(1, sorted_idx, remove)
                next_logits[indices_to_remove] = float("-inf")

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)

            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return input_ids
