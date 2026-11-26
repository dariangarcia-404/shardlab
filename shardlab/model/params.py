"""Parameter counting, including the per-GPU split under tensor parallelism.

Tensor parallelism follows Megatron-LM (Shoeybi et al., 2019): attention heads
and the MLP's inner dimension are split column/row-wise across ``tp`` ranks,
the embedding and output projection are split along the vocabulary, and
LayerNorm/RMSNorm weights plus row-parallel biases are replicated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from shardlab.configs import TransformerConfig


@dataclass(frozen=True)
class ParamCounts:
    """Parameter counts (elements) for one model replica on one TP rank."""

    embedding: int  # token (+ position) embeddings
    per_layer: int
    n_layers: int
    final_norm: int
    lm_head: int  # 0 when tied to the token embedding
    per_layer_matmul: int  # weights that participate in GEMMs (for FLOP counts)

    @property
    def layers(self) -> int:
        return self.per_layer * self.n_layers

    @property
    def root(self) -> int:
        """Parameters outside the transformer blocks (FSDP's root unit)."""
        return self.embedding + self.final_norm + self.lm_head

    @property
    def total(self) -> int:
        return self.layers + self.root


def count_params(cfg: TransformerConfig, tp: int = 1) -> ParamCounts:
    """Count parameters held by one tensor-parallel rank (``tp=1``: the full model)."""
    if cfg.n_heads % tp or cfg.kv_heads % tp or cfg.ffn_hidden % tp:
        raise ValueError(
            f"tp={tp} must divide n_heads={cfg.n_heads}, n_kv_heads={cfg.kv_heads} "
            f"and ffn_hidden={cfg.ffn_hidden}"
        )
    h, f, d = cfg.hidden, cfg.ffn_hidden, cfg.head_dim
    a, kv = cfg.n_heads, cfg.kv_heads
    vocab_local = math.ceil(cfg.vocab_size / tp)

    if cfg.arch == "gpt2":
        qkv = h * (a + 2 * kv) * d // tp + (a + 2 * kv) * d // tp  # column-parallel W + b
        proj = h * h // tp + h  # row-parallel W, replicated bias
        fc1 = h * f // tp + f // tp
        fc2 = f * h // tp + h
        norms = 2 * 2 * h  # two LayerNorms with weight and bias
        per_layer = qkv + proj + fc1 + fc2 + norms
        matmul = (h * (a + 2 * kv) * d + h * h + 2 * h * f) // tp
        embedding = vocab_local * h + cfg.max_seq_len * h  # learned positions, replicated
        final_norm = 2 * h
    else:
        attn = (h * a * d + 2 * h * kv * d + h * h) // tp
        mlp = 3 * h * f // tp  # SwiGLU: gate, up, down
        per_layer = attn + mlp + 2 * h  # two RMSNorm weights
        matmul = attn + mlp
        embedding = vocab_local * h
        final_norm = h
    lm_head = 0 if cfg.tied else vocab_local * h
    return ParamCounts(
        embedding=embedding,
        per_layer=per_layer,
        n_layers=cfg.n_layers,
        final_norm=final_norm,
        lm_head=lm_head,
        per_layer_matmul=matmul,
    )
