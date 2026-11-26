"""Per-GPU memory breakdown for a training step.

Model-state accounting follows Rajbhandari et al., "ZeRO: Memory
Optimizations Toward Training Trillion Parameter Models" (SC'20), Section 5,
with PyTorch FSDP semantics for stages 2 and 3 (the sharded FlatParameter
doubles as the fp32 master copy, and its gradient is kept in that dtype).
See ``docs/formulas.md`` for the full derivation and where it deviates from
the paper's DeepSpeed-centric numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shardlab.configs import GPUSpec, TransformerConfig
from shardlab.model.activations import ActivationEstimate, activation_memory
from shardlab.model.params import ParamCounts, count_params
from shardlab.model.policy import (
    Assumptions,
    OptimizerSpec,
    PrecisionPolicy,
    Strategy,
    Workload,
)

GiB = 1024**3


@dataclass(frozen=True)
class Topology:
    n_gpus: int
    gpus_per_node: int = 8

    @property
    def n_nodes(self) -> int:
        return max(1, -(-self.n_gpus // self.gpus_per_node))


def dp_degree(topo: Topology, st: Strategy) -> int:
    if topo.n_gpus % st.tp:
        raise ValueError(f"tp={st.tp} does not divide n_gpus={topo.n_gpus}")
    return topo.n_gpus // st.tp


def shard_group_size(topo: Topology, st: Strategy) -> int:
    """Number of ranks the model states are sharded over (``N_d`` in the ZeRO paper)."""
    dp = dp_degree(topo, st)
    if st.zero_stage == 0:
        return 1
    if st.kind == "hybrid":
        return max(1, min(dp, topo.gpus_per_node // st.tp))
    return dp


@dataclass
class MemoryBreakdown:
    """Bytes per GPU. ``total`` is a conservative peak: all transients coincide."""

    params: float
    grads: float
    master_params: float
    optimizer_states: float
    activations: float
    unsharded_params: float  # FSDP all-gathered parameter buffers (transient)
    unsharded_grads: float  # full-size gradient of one unit before reduce-scatter
    fragmentation: float
    runtime_reserve: float
    shard_group: int
    params_counts: ParamCounts
    act: ActivationEstimate
    detail: dict[str, float] = field(default_factory=dict)

    @property
    def model_states(self) -> float:
        return self.params + self.grads + self.master_params + self.optimizer_states

    @property
    def temporary(self) -> float:
        return self.unsharded_params + self.unsharded_grads

    @property
    def total(self) -> float:
        return (self.model_states + self.activations + self.temporary
                + self.fragmentation + self.runtime_reserve)

    def as_gib(self) -> dict[str, float]:
        return {
            "params": self.params / GiB,
            "grads": self.grads / GiB,
            "optimizer (+master)": (self.optimizer_states + self.master_params) / GiB,
            "activations": self.activations / GiB,
            "temp buffers": self.temporary / GiB,
            "frag+runtime": (self.fragmentation + self.runtime_reserve) / GiB,
            "total": self.total / GiB,
        }


def memory_breakdown(
    cfg: TransformerConfig,
    workload: Workload,
    precision: PrecisionPolicy,
    optimizer: OptimizerSpec,
    strategy: Strategy,
    topo: Topology,
    assumptions: Assumptions | None = None,
) -> MemoryBreakdown:
    asm = assumptions or Assumptions()
    pc = count_params(cfg, strategy.tp)
    psi = pc.total
    n = shard_group_size(topo, strategy)
    z = strategy.zero_stage
    p, g, m = precision.param_bytes, precision.grad_bytes, precision.master_bytes
    o = optimizer.state_bytes
    sb = precision.shard_bytes

    detail: dict[str, float] = {}
    params: float
    grads: float
    master: float
    opt: float
    unsharded_params = 0.0
    unsharded_grads = 0.0
    if z == 0:  # DDP: everything replicated (gradient_as_bucket_view=True assumed)
        params, grads, master, opt = psi * p, psi * g, psi * m, psi * o
    elif z == 1:  # optimizer states (and master weights) partitioned
        params, grads, master, opt = psi * p, psi * g, psi * m / n, psi * o / n
    else:  # FSDP: sharded FlatParameter (the master copy) and sharded grads
        params, grads, master, opt = psi * sb / n, psi * sb / n, 0.0, psi * o / n
        # Before reduce-scatter, one unit's gradient exists at full size.
        unsharded_grads = pc.per_layer * g
        if z == 2:
            # SHARD_GRAD_OP: all-gathered once in forward, kept until backward ends.
            unsharded_params = psi * p
            detail["unsharded after forward"] = psi * p
        else:
            # FULL_SHARD: the root unit (embeddings/head) is not resharded after
            # forward; layer units are gathered just in time, with prefetch.
            root = pc.root * p
            inflight = strategy.inflight_units * pc.per_layer * p
            unsharded_params = root + inflight
            detail["unsharded after forward"] = root
        if n == 1:  # nothing to shard: FSDP uses the parameters in place
            unsharded_params = unsharded_grads = 0.0
            detail["unsharded after forward"] = 0.0

    if strategy.tp > 1:
        # PyTorch's vocab-parallel embedding backward produces a replicated, full-vocabulary
        # weight gradient (measured), re-sharded afterwards.
        emb_grad = cfg.vocab_size * cfg.hidden * g
        unsharded_grads += emb_grad
        detail["tp embedding grad (replicated, transient)"] = emb_grad

    act = activation_memory(cfg, workload, precision, strategy)
    activations = act.peak
    dynamic = activations + unsharded_params + unsharded_grads
    return MemoryBreakdown(
        params=params,
        grads=grads,
        master_params=master,
        optimizer_states=opt,
        activations=activations,
        unsharded_params=unsharded_params,
        unsharded_grads=unsharded_grads,
        fragmentation=asm.fragmentation * dynamic,
        runtime_reserve=asm.runtime_reserve_gib * GiB,
        shard_group=n,
        params_counts=pc,
        act=act,
        detail=detail,
    )


def fits(mb: MemoryBreakdown, gpu: GPUSpec) -> bool:
    return mb.total <= gpu.memory_gib * GiB
