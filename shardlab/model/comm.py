"""Per-step communication volume and its time on a given interconnect.

Bandwidth-only (alpha-beta with alpha = 0) ring model, as in the NCCL
performance notes: for a payload of ``S`` bytes over ``n`` ranks each rank
sends ``S*(n-1)/n`` bytes for an all-gather or a reduce-scatter and
``2*S*(n-1)/n`` for an all-reduce (= reduce-scatter + all-gather).
Volumes follow ZeRO (Rajbhandari et al., 2020, Section 7): DDP and ZeRO-1/2
move 2*Psi elements per step, ZeRO-3 moves 3*Psi (1.5x). Tensor-parallel
volume follows Megatron-LM (Narayanan et al., 2021): 2 all-reduces of the
``s*b*h`` activation per layer in forward and 2 in backward.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shardlab.configs import GPUSpec, TransformerConfig
from shardlab.model.memory import Topology, dp_degree, shard_group_size
from shardlab.model.params import count_params
from shardlab.model.policy import Assumptions, PrecisionPolicy, Strategy, Workload


def ring_factor(n: int) -> float:
    return (n - 1) / n if n > 1 else 0.0


@dataclass
class Collective:
    op: str  # "all-reduce" | "reduce-scatter" | "all-gather"
    group: str  # "dp" | "dp-intra" | "dp-inter" | "tp"
    payload_bytes: float  # logical size of the full tensor, per call
    calls: int  # per optimizer step
    group_size: int

    @property
    def wire_bytes(self) -> float:
        """Bytes each rank sends per optimizer step."""
        k = 2.0 if self.op == "all-reduce" else 1.0
        return k * ring_factor(self.group_size) * self.payload_bytes * self.calls


@dataclass
class CommVolume:
    collectives: list[Collective] = field(default_factory=list)

    def wire_bytes(self, op: str | None = None, group_prefix: str | None = None) -> float:
        return sum(
            c.wire_bytes
            for c in self.collectives
            if (op is None or c.op == op)
            and (group_prefix is None or c.group.startswith(group_prefix))
        )

    @property
    def total(self) -> float:
        return self.wire_bytes()

    def by_op(self) -> dict[str, float]:
        return {op: self.wire_bytes(op) for op in ("all-reduce", "reduce-scatter", "all-gather")}


def comm_volume(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy, st: Strategy,
                topo: Topology) -> CommVolume:
    pc = count_params(cfg, st.tp)
    psi = pc.total
    dp = dp_degree(topo, st)
    n = shard_group_size(topo, st)
    G = w.grad_accum
    pbytes, gbytes = psi * prec.param_bytes, psi * prec.grad_bytes
    cv = CommVolume()
    add = cv.collectives.append

    if dp > 1:
        if st.kind == "ddp":
            add(Collective("all-reduce", "dp", gbytes, 1, dp))  # no_sync() while accumulating
        elif st.kind == "zero1":
            add(Collective("reduce-scatter", "dp", gbytes, 1, dp))
            add(Collective("all-gather", "dp", pbytes, 1, dp))
        elif st.kind == "zero2":
            add(Collective("all-gather", "dp", pbytes, G, dp))  # forward
            add(Collective("reduce-scatter", "dp", gbytes, G, dp))
        else:
            grp = "dp-intra" if st.kind == "hybrid" else "dp"
            add(Collective("all-gather", grp, pbytes, 2 * G, n))  # forward + backward
            add(Collective("reduce-scatter", grp, gbytes, G, n))
            replicas = dp // n
            if st.kind == "hybrid" and replicas > 1:
                add(Collective("all-reduce", "dp-inter", gbytes / n, G, replicas))

    if st.tp > 1:
        act = w.seq_len * w.micro_batch * cfg.hidden * prec.activation_bytes
        per_layer = 4 + (2 if st.activation_checkpointing else 0)  # recompute repeats fwd
        # With sequence parallelism each all-reduce becomes an all-gather plus a
        # reduce-scatter of the same total volume.
        add(Collective("all-reduce", "tp", act, per_layer * cfg.n_layers * G, st.tp))
    return cv


def group_bandwidth(group: str, st: Strategy, topo: Topology, gpu: GPUSpec,
                    asm: Assumptions) -> float:
    """Achievable per-rank bandwidth (bytes/s) for a collective over ``group``.

    TP sits innermost (within a node). A DP collective is bottlenecked by the
    NIC as soon as its ranks span more than one node.
    """
    intra = gpu.intra_node_GBps * 1e9 * asm.link_efficiency
    inter = gpu.inter_node_GBps * 1e9 * asm.link_efficiency
    if group in ("tp", "dp-intra"):
        return intra
    if group == "dp-inter":
        return inter
    return intra if topo.n_gpus <= topo.gpus_per_node else inter


def comm_time(cv: CommVolume, st: Strategy, topo: Topology, gpu: GPUSpec,
              asm: Assumptions) -> dict[str, float]:
    """Seconds per optimizer step spent in TP and DP collectives."""
    out = {"tp": 0.0, "dp": 0.0}
    for c in cv.collectives:
        t = c.wire_bytes / group_bandwidth(c.group, st, topo, gpu, asm)
        out["tp" if c.group == "tp" else "dp"] += t
    return out
