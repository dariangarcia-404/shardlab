"""Per-step communication volume and its time on a given interconnect.

Bandwidth-only (alpha-beta with alpha = 0) ring model, as in the NCCL
performance notes: for a payload of ``S`` bytes over ``n`` ranks each rank
sends ``S*(n-1)/n`` bytes for an all-gather or a reduce-scatter and
``2*S*(n-1)/n`` for an all-reduce (= reduce-scatter + all-gather).
Volumes follow ZeRO (Rajbhandari et al., 2020, Section 7): DDP and ZeRO-1/2
move 2*Psi elements per step, ZeRO-3 moves 3*Psi (1.5x) minus the root unit,
which FSDP keeps gathered from forward into backward. Tensor-parallel volume
follows Megatron-LM (Narayanan et al., 2021): 2 all-reduces of the ``s*b*h``
activation per layer in forward and 2 in backward, plus the vocab-parallel
embedding, LM head and loss. Every term was checked against the collectives
issued by real runs (``shardlab.validation``; see ``docs/formulas.md``).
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
    what: str = ""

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
    pbytes, gbytes = psi * prec.param_bytes, psi * prec.grad_reduce_bytes
    cv = CommVolume()
    add = cv.collectives.append

    if dp > 1:
        if st.kind == "ddp":  # no_sync() while accumulating
            add(Collective("all-reduce", "dp", gbytes, 1, dp, "gradients"))
        elif st.kind == "zero1":
            add(Collective("reduce-scatter", "dp", gbytes, 1, dp, "gradients"))
            add(Collective("all-gather", "dp", pbytes, 1, dp, "updated parameters"))
        elif st.kind == "zero2":
            add(Collective("all-gather", "dp", pbytes, G, dp, "parameters, forward"))
            add(Collective("reduce-scatter", "dp", gbytes, G, dp, "gradients"))
        else:
            grp = "dp-intra" if st.kind == "hybrid" else "dp"
            add(Collective("all-gather", grp, pbytes, G, n, "parameters, forward"))
            # The root unit is not resharded after forward, so backward gathers only the
            # layers (measured: FSDP1 and FSDP2 with reshard_after_forward=None).
            add(Collective("all-gather", grp, (psi - pc.root) * prec.param_bytes, G, n,
                           "parameters, backward (all but the root unit)"))
            add(Collective("reduce-scatter", grp, gbytes, G, n, "gradients"))
            replicas = dp // n
            if st.kind == "hybrid" and replicas > 1:
                add(Collective("all-reduce", "dp-inter", gbytes / n, G, replicas,
                               "gradient shards across replicas"))

    if st.tp > 1:
        cv.collectives += tp_collectives(cfg, w, prec, st)
    return cv


def tp_collectives(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy, st: Strategy
                   ) -> list[Collective]:
    """Tensor-(sequence-)parallel collectives per optimizer step, all within the TP group.

    ``A = s*b*h`` activation bytes. Each layer has two TP regions (attention, MLP), each
    entered by a column-parallel GEMM on a replicated input and left by a row-parallel
    GEMM whose output partial sums are reduced:

    * forward, per region: all-reduce of the output (SP: all-gather of the input,
      reduce-scatter of the output); checkpointing replays these during backward;
    * backward, per region: all-reduce of the input gradient (SP: all-gather of the
      output gradient, reduce-scatter of the input gradient);
    * vocab-parallel embedding: all-reduce in forward (SP: reduce-scatter, and an
      all-gather of the gradient in backward; with learned absolute positions, added to
      the full sequence, all-reduce then split, as Megatron-LM does);
    * LM head: all-reduce of its input gradient (SP: all-gather of the input,
      reduce-scatter of its gradient);
    * vocab-parallel cross-entropy: three all-reduces of ``s*b`` fp32 values (max,
      sum of exponentials, target logit);
    * SP only: one all-reduce per norm weight (and bias) gradient, since each rank's is a
      partial sum over its sequence shard;
    * SP with ``sp_regather`` (Megatron-LM): the column-parallel GEMM inputs are gathered
      again in backward for the weight gradients (+2 per layer, +1 for the LM head).
    """
    t, G, L = st.tp, w.grad_accum, cfg.n_layers
    A = w.seq_len * w.micro_batch * cfg.hidden * prec.activation_bytes
    fwd = 2 * L * (2 if st.activation_checkpointing else 1)
    bwd = 2 * L
    out: list[Collective] = []
    if not st.sequence_parallel:
        out.append(Collective("all-reduce", "tp", A, (fwd + bwd + 2) * G, t,
                              "activations: layers, embedding output, LM-head input grad"))
    else:
        learned_pos = cfg.arch == "gpt2"  # positions are added before the sequence split
        regather = (2 * L + 1) if st.sp_regather else 0
        out.append(Collective("all-gather", "tp", A, (fwd + bwd + 2 + regather) * G, t,
                              "activations: layers, LM-head input, embedding grad"))
        out.append(Collective("reduce-scatter", "tp", A,
                              (fwd + bwd + 1 + (0 if learned_pos else 1)) * G, t,
                              "activations: layers, LM-head input grad, embedding output"))
        if learned_pos:
            out.append(Collective("all-reduce", "tp", A, G, t, "embedding output"))
        tensors = 2 if cfg.arch == "gpt2" else 1  # LayerNorm weight + bias; RMSNorm weight
        out.append(Collective("all-reduce", "tp", cfg.hidden * prec.grad_bytes,
                              tensors * (2 * L + 1) * G, t, "norm weight gradients"))
    out.append(Collective("all-reduce", "tp", w.seq_len * w.micro_batch * 4, 3 * G, t,
                          "vocab-parallel cross-entropy statistics"))
    return out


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
