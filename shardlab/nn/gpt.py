"""A small, readable decoder-only transformer built from a :class:`TransformerConfig`.

The same config object drives both this PyTorch module and the analytical
model in :mod:`shardlab.model`, so parameter counts and activation footprints
can be compared exactly. The implementation is deliberately plain eager
PyTorch: each op's saved tensors are predictable, which is what the
activation-memory formulas in ``docs/formulas.md`` assume.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from shardlab.configs import TransformerConfig

AttentionImpl = Literal["eager", "sdpa"]


class _RMSNormFn(torch.autograd.Function):
    """RMSNorm that saves only its input and 1/rms, like fused GPU kernels do.

    The composite ``F.rms_norm`` additionally saves the normalised activations
    (one extra ``s*b*h`` tensor per norm) for the weight gradient; recomputing
    them in backward is what fused implementations (apex, Transformer Engine,
    Liger) do and what the activation formulas assume.
    """

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, eps: float) -> Tensor:  # type: ignore[override]
        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(x, weight, rstd)
        return (xf * rstd).to(x.dtype) * weight

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor, None]:  # type: ignore[override]
        x, weight, rstd = ctx.saved_tensors
        xhat = x.float() * rstd
        g = grad.float()
        gw = (g * xhat).sum(dim=tuple(range(g.dim() - 1))).to(weight.dtype)
        gx_hat = g * weight.float()
        gx = rstd * (gx_hat - xhat * (gx_hat * xhat).mean(-1, keepdim=True))
        return gx.to(x.dtype), gw, None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return _RMSNormFn.apply(x, self.weight, self.eps)  # type: ignore[no-any-return]


def _rope_tables(seq_len: int, head_dim: int, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    emb = torch.cat([freqs, freqs], dim=-1)  # (s, d)
    return emb.cos(), emb.sin()


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class Attention(nn.Module):
    causal: Tensor
    cos: Tensor
    sin: Tensor

    def __init__(self, cfg: TransformerConfig, impl: AttentionImpl, dropout: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.impl = impl
        self.dropout = dropout
        h, d = cfg.hidden, cfg.head_dim
        if cfg.arch == "gpt2":  # fused QKV with bias, as in GPT-2
            self.qkv = nn.Linear(h, 3 * h)
            self.proj = nn.Linear(h, h)
        else:  # separate bias-free projections, as in Llama
            self.wq = nn.Linear(h, cfg.n_heads * d, bias=False)
            self.wk = nn.Linear(h, cfg.kv_heads * d, bias=False)
            self.wv = nn.Linear(h, cfg.kv_heads * d, bias=False)
            self.proj = nn.Linear(h, h, bias=False)
        s = cfg.max_seq_len
        self.register_buffer(
            "causal", torch.ones(s, s, dtype=torch.bool).tril().logical_not(), persistent=False
        )
        if cfg.arch == "llama":
            cos, sin = _rope_tables(s, d)
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        cfg = self.cfg
        b, s, _ = x.shape
        a, kv, d = cfg.n_heads, cfg.kv_heads, cfg.head_dim
        if cfg.arch == "gpt2":
            qkv = self.qkv(x)
            # Under tensor parallelism this rank holds a/t query and kv/t key/value heads
            # (the fused weight is stored per-rank as [q_r; k_r; v_r], as in Megatron-LM).
            kv_w = qkv.shape[-1] * kv // (a + 2 * kv)
            q, k, v = qkv.split([qkv.shape[-1] - 2 * kv_w, kv_w, kv_w], dim=-1)
        else:
            q, k, v = self.wq(x), self.wk(x), self.wv(x)
        # Head counts come from the tensors, so a tensor-parallel shard works unchanged.
        q = q.view(b, s, -1, d).transpose(1, 2)  # (b, heads, s, d)
        k = k.view(b, s, -1, d).transpose(1, 2)
        v = v.view(b, s, -1, d).transpose(1, 2)
        if cfg.arch == "llama":
            cos, sin = self.cos[:s], self.sin[:s]
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        p = self.dropout if self.training else 0.0
        if self.impl == "sdpa":
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=p, is_causal=True, enable_gqa=kv != a
            )
        else:
            if kv != a:  # eager GQA: materialise the shared K/V heads
                k = k.repeat_interleave(a // kv, dim=1)
                v = v.repeat_interleave(a // kv, dim=1)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(d))
            att = att.masked_fill(self.causal[:s, :s], float("-inf"))
            att = att.softmax(dim=-1)
            if p > 0:
                att = F.dropout(att, p)
            y = att @ v
        y = y.transpose(1, 2).contiguous().view(b, s, -1)
        y = self.proj(y)
        return F.dropout(y, p) if p > 0 else y


class MLP(nn.Module):
    def __init__(self, cfg: TransformerConfig, dropout: float) -> None:
        super().__init__()
        self.arch = cfg.arch
        self.dropout = dropout
        h, f = cfg.hidden, cfg.ffn_hidden
        if cfg.arch == "gpt2":
            self.fc1 = nn.Linear(h, f)
            self.fc2 = nn.Linear(f, h)
        else:
            self.w1 = nn.Linear(h, f, bias=False)
            self.w3 = nn.Linear(h, f, bias=False)
            self.w2 = nn.Linear(f, h, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if self.arch == "gpt2":
            y = self.fc2(F.gelu(self.fc1(x)))
        else:
            y = self.w2(F.silu(self.w1(x)) * self.w3(x))
        p = self.dropout if self.training else 0.0
        return F.dropout(y, p) if p > 0 else y


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig, attn_impl: AttentionImpl, dropout: float) -> None:
        super().__init__()
        norm = (lambda: nn.LayerNorm(cfg.hidden)) if cfg.arch == "gpt2" else (
            lambda: RMSNorm(cfg.hidden)
        )
        self.norm1 = norm()
        self.attn = Attention(cfg, attn_impl, dropout)
        self.norm2 = norm()
        self.mlp = MLP(cfg, dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    """Decoder-only LM. ``forward(idx, targets)`` returns the mean cross-entropy loss."""

    def __init__(
        self,
        cfg: TransformerConfig,
        *,
        attn_impl: AttentionImpl = "eager",
        dropout: float = 0.0,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.activation_checkpointing = activation_checkpointing
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.hidden) if cfg.arch == "gpt2" else None
        # Hook point after the embeddings (no parameters, saves nothing); tensor parallelism
        # uses it to split the sequence before the first block under sequence parallelism.
        self.embed_out = nn.Identity()
        self.blocks = nn.ModuleList(
            [Block(cfg, attn_impl, dropout) for _ in range(cfg.n_layers)]
        )
        self.norm_f: nn.Module = (
            nn.LayerNorm(cfg.hidden) if cfg.arch == "gpt2" else RMSNorm(cfg.hidden)
        )
        self.lm_head = None if cfg.tied else nn.Linear(cfg.hidden, cfg.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: Tensor, targets: Tensor) -> Tensor:
        b, s = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb.weight[:s]
        x = self.embed_out(x)
        for blk in self.blocks:
            if self.activation_checkpointing and self.training:
                # Reentrant checkpointing: only the block input is saved for
                # backward, and the saved-tensor hooks used for measurement see it.
                x = checkpoint(blk, x, use_reentrant=True)
            else:
                x = blk(x)
        x = self.norm_f(x)
        w = self.tok_emb.weight if self.lm_head is None else self.lm_head.weight
        logits = F.linear(x, w)
        return F.cross_entropy(logits.view(b * s, -1).float(), targets.reshape(b * s))
