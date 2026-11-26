"""The knobs of a training setup: precision, optimizer, parallelism, workload."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

AttentionKind = Literal["eager", "flash"]


@dataclass(frozen=True)
class PrecisionPolicy:
    """Bytes per element for each kind of tensor.

    ``master_bytes`` is the fp32 master copy kept by mixed-precision training
    (0 when the parameters themselves are fp32). Under FSDP the sharded
    FlatParameter *is* the master copy, so for ZeRO-2/3 the model stores
    sharded parameters and sharded gradients at ``max(param, master)`` bytes.
    """

    name: str
    param_bytes: int  # compute copy of the weights
    grad_bytes: int  # gradients as produced by backward / reduced across DP
    master_bytes: int  # fp32 master weights (0 = none)
    activation_bytes: int
    #: dtype of data-parallel gradient reductions (0 = the gradient dtype). FSDP's
    #: ``reduce_dtype=torch.float32`` with bf16 compute doubles this traffic.
    reduce_bytes: int = 0

    @property
    def grad_reduce_bytes(self) -> int:
        return self.reduce_bytes or self.grad_bytes

    @property
    def shard_bytes(self) -> int:
        """Storage dtype of FSDP's sharded FlatParameter and its gradient."""
        return self.master_bytes or self.param_bytes


PRECISIONS: dict[str, PrecisionPolicy] = {
    p.name: p
    for p in [
        PrecisionPolicy("fp32", 4, 4, 0, 4),
        # Mixed precision as in the ZeRO paper: 16-bit params + grads, fp32 master (K=12 w/ Adam).
        PrecisionPolicy("bf16-mixed", 2, 2, 4, 2),
        PrecisionPolicy("fp16-mixed", 2, 2, 4, 2),
    ]
}


@dataclass(frozen=True)
class OptimizerSpec:
    """Optimizer state bytes per parameter (excluding any fp32 master copy)."""

    name: str
    state_bytes: float


OPTIMIZERS: dict[str, OptimizerSpec] = {
    o.name: o
    for o in [
        OptimizerSpec("adamw", 8.0),  # exp_avg + exp_avg_sq in fp32
        # bitsandbytes-style blockwise 8-bit Adam (Dettmers et al., 2022): two uint8 states
        # plus one fp32 absmax per 2048-element block per state.
        OptimizerSpec("adam8bit", 2.0 + 2 * 4 / 2048),
        OptimizerSpec("sgd-momentum", 4.0),
        OptimizerSpec("sgd", 0.0),
    ]
}

StrategyKind = Literal["ddp", "zero1", "zero2", "zero3", "hybrid"]

#: ZeRO stage implied by each strategy kind.
ZERO_STAGE: dict[str, int] = {"ddp": 0, "zero1": 1, "zero2": 2, "zero3": 3, "hybrid": 3}

#: The PyTorch spelling of each strategy.
TORCH_NAME: dict[str, str] = {
    "ddp": "DDP (or FSDP NO_SHARD)",
    "zero1": "ZeRO-1 (ZeroRedundancyOptimizer)",
    "zero2": "FSDP SHARD_GRAD_OP",
    "zero3": "FSDP FULL_SHARD",
    "hybrid": "FSDP HYBRID_SHARD",
}


@dataclass(frozen=True)
class Strategy:
    """How the model is laid out over ``n_gpus`` devices.

    ``dp = n_gpus // tp``. ZeRO stages shard across the data-parallel group,
    except ``hybrid`` (HYBRID_SHARD / ZeRO++ hpZ-style), which shards only
    within a node and replicates across nodes.
    """

    kind: StrategyKind = "ddp"
    tp: int = 1
    sequence_parallel: bool = False
    #: Sequence parallelism only: keep the sequence-sharded input of each column-parallel
    #: GEMM and all-gather it again in backward (Megatron-LM; Korthikanti et al.'s
    #: ``(34 + 5as/h)/t``). PyTorch's ``parallelize_module`` (False) saves the all-gathered
    #: input instead: two full ``s*b*h`` tensors per layer plus the LM-head input, and no
    #: backward all-gather.
    sp_regather: bool = False
    activation_checkpointing: bool = False
    #: FSDP units whose unsharded params can be live at once under ZeRO-3
    #: (the current unit plus one prefetched by BACKWARD_PRE / forward prefetch).
    inflight_units: int = 2

    @property
    def zero_stage(self) -> int:
        return ZERO_STAGE[self.kind]

    def label(self) -> str:
        s: str = self.kind
        if self.tp > 1:
            s += f"+tp{self.tp}" + ("sp" if self.sequence_parallel else "")
        if self.activation_checkpointing:
            s += "+ckpt"
        return s

    def with_(self, **kw: object) -> Strategy:
        return replace(self, **kw)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Workload:
    micro_batch: int = 1
    seq_len: int = 2048
    grad_accum: int = 1
    attention: AttentionKind = "flash"
    dropout: bool = False
    #: Bytes per element of a stored dropout mask. CUDA's fused ``native_dropout``
    #: keeps a bool mask (1, Korthikanti et al.'s assumption); PyTorch's CPU path
    #: keeps a scaled mask in the activation dtype.
    dropout_mask_bytes: int = 1

    def with_(self, **kw: object) -> Workload:
        return replace(self, **kw)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Assumptions:
    """Explicit fudge factors. Everything the estimate depends on is listed here."""

    #: Fraction of spec-sheet peak FLOP/s achieved by the training step (MFU-like).
    compute_efficiency: float = 0.5
    #: Fraction of nominal link bandwidth achieved by collectives (bus bandwidth).
    link_efficiency: float = 0.8
    #: Caching-allocator fragmentation, as a fraction of the dynamic (non-state) memory.
    fragmentation: float = 0.10
    #: CUDA context, NCCL buffers, cuBLAS workspaces, etc.
    runtime_reserve_gib: float = 1.0

    def with_(self, **kw: object) -> Assumptions:
        return replace(self, **kw)  # type: ignore[arg-type]
