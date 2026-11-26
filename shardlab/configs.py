"""Model architectures and GPU specifications used by the planner.

Everything here is plain data. Parameter counts are derived from the
architecture (see :mod:`shardlab.model.params`) rather than hard-coded, and
the tests check them against the published sizes of the reference models.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

Arch = Literal["gpt2", "llama"]


@dataclass(frozen=True)
class TransformerConfig:
    """Decoder-only transformer architecture.

    ``arch="gpt2"``: LayerNorm with bias, fused QKV with bias, GELU MLP,
    learned absolute position embeddings, tied input/output embeddings.

    ``arch="llama"``: RMSNorm, no biases, rotary position embeddings,
    grouped-query attention (``n_kv_heads``), SwiGLU MLP, untied embeddings.
    """

    name: str
    arch: Arch
    n_layers: int
    hidden: int
    n_heads: int
    vocab_size: int
    ffn_hidden: int
    n_kv_heads: int | None = None
    max_seq_len: int = 2048
    tie_embeddings: bool | None = None

    def __post_init__(self) -> None:
        if self.hidden % self.n_heads:
            raise ValueError(f"hidden={self.hidden} not divisible by n_heads={self.n_heads}")
        if self.n_heads % self.kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    @property
    def head_dim(self) -> int:
        return self.hidden // self.n_heads

    @property
    def tied(self) -> bool:
        if self.tie_embeddings is not None:
            return self.tie_embeddings
        return self.arch == "gpt2"

    def with_(self, **kw: object) -> TransformerConfig:
        return replace(self, **kw)  # type: ignore[arg-type]


def _gpt2(name: str, n_layers: int, hidden: int, n_heads: int) -> TransformerConfig:
    return TransformerConfig(
        name=name,
        arch="gpt2",
        n_layers=n_layers,
        hidden=hidden,
        n_heads=n_heads,
        vocab_size=50257,
        ffn_hidden=4 * hidden,
        max_seq_len=1024,
    )


MODELS: dict[str, TransformerConfig] = {
    c.name: c
    for c in [
        _gpt2("gpt2-small", 12, 768, 12),
        _gpt2("gpt2-medium", 24, 1024, 16),
        _gpt2("gpt2-large", 36, 1280, 20),
        _gpt2("gpt2-xl", 48, 1600, 25),
        TransformerConfig("llama-7b", "llama", 32, 4096, 32, 32000, 11008, max_seq_len=2048),
        TransformerConfig("llama-13b", "llama", 40, 5120, 40, 32000, 13824, max_seq_len=2048),
        TransformerConfig(
            "llama-70b", "llama", 80, 8192, 64, 32000, 28672, n_kv_heads=8, max_seq_len=4096
        ),
        TransformerConfig(
            "llama3-8b", "llama", 32, 4096, 32, 128256, 14336, n_kv_heads=8, max_seq_len=8192
        ),
    ]
}


@dataclass(frozen=True)
class GPUSpec:
    """Accelerator + node description.

    Numbers are vendor spec-sheet values (dense, no sparsity). Real kernels
    reach a fraction of them; that fraction is an explicit planner input
    (``mfu``/``link_efficiency``), not baked in here.
    """

    name: str
    memory_gib: float
    bf16_tflops: float
    fp32_tflops: float
    intra_node_GBps: float  # per-GPU, per-direction (NVLink or PCIe)
    inter_node_GBps: float  # per-GPU, per-direction NIC bandwidth
    gpus_per_node: int = 8

    def with_(self, **kw: object) -> GPUSpec:
        return replace(self, **kw)  # type: ignore[arg-type]


GPUS: dict[str, GPUSpec] = {
    g.name: g
    for g in [
        # NVLink4: 900 GB/s bidirectional = 450 GB/s per direction. 400 Gb/s NIC per GPU.
        GPUSpec("h100-80g", 80, 989.0, 67.0, 450.0, 50.0),
        GPUSpec("h200-141g", 141, 989.0, 67.0, 450.0, 50.0),
        # NVLink3: 600 GB/s bidirectional. 200 Gb/s NIC per GPU.
        GPUSpec("a100-80g", 80, 312.0, 19.5, 300.0, 25.0),
        GPUSpec("a100-40g", 40, 312.0, 19.5, 300.0, 25.0),
        # PCIe Gen4 x16 cards (32 GB/s per direction nominal), commodity 100 GbE shared by 8.
        GPUSpec("l40s-48g", 48, 362.0, 91.6, 32.0, 1.5625),
        GPUSpec("a10-24g", 24, 125.0, 31.2, 32.0, 1.5625),
        GPUSpec("l4-24g", 24, 121.0, 30.3, 32.0, 1.5625),
        GPUSpec("rtx4090-24g", 24, 165.0, 82.6, 32.0, 1.5625),
    ]
}


def get_model(name: str) -> TransformerConfig:
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}") from None


def get_gpu(name: str) -> GPUSpec:
    try:
        return GPUS[name]
    except KeyError:
        raise KeyError(f"unknown gpu {name!r}; choose from {sorted(GPUS)}") from None
