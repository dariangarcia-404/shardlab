"""Enumerate parallelism strategies, keep the ones that fit, recommend one.

"Cheapest" = the highest estimated training throughput (tokens/s per GPU,
with DP communication overlapped), i.e. the fewest GPU-hours per token among
configurations that fit in memory. Ties, which
are common when communication hides behind compute, go to the simpler
strategy: less sharding, no tensor parallelism, no recomputation.
"""

from __future__ import annotations

from dataclasses import dataclass

from shardlab.configs import GPUSpec, TransformerConfig
from shardlab.model.memory import GiB, MemoryBreakdown, Topology, fits, memory_breakdown
from shardlab.model.perf import StepTime, step_time
from shardlab.model.policy import (
    Assumptions,
    OptimizerSpec,
    PrecisionPolicy,
    Strategy,
    StrategyKind,
    Workload,
)

KIND_ORDER: dict[str, int] = {"ddp": 0, "zero1": 1, "zero2": 2, "zero3": 3, "hybrid": 4}


@dataclass
class Candidate:
    strategy: Strategy
    memory: MemoryBreakdown
    time: StepTime
    fits: bool
    #: Tokens one GPU contributes per optimizer step (TP ranks share a micro-batch).
    tokens_per_gpu_step: float

    @property
    def tokens_per_s_per_gpu(self) -> float:
        """Throughput at the optimistic (overlapped) end of the step-time range."""
        return 0.0 if self.time.lower_s == 0 else self.tokens_per_gpu_step / self.time.lower_s

    def simplicity(self) -> tuple[int, int, int]:
        st = self.strategy
        return (int(st.activation_checkpointing), st.tp, KIND_ORDER[st.kind])


def candidate_strategies(cfg: TransformerConfig, topo: Topology, max_tp: int | None = None,
                         sequence_parallel: bool = True) -> list[Strategy]:
    max_tp = max_tp or topo.gpus_per_node
    tps = [
        t for t in (1, 2, 4, 8, 16)
        if t <= max_tp and t <= topo.gpus_per_node and topo.n_gpus % t == 0
        and cfg.n_heads % t == 0 and cfg.kv_heads % t == 0 and cfg.ffn_hidden % t == 0
    ]
    out: list[Strategy] = []
    for tp in tps:
        dp = topo.n_gpus // tp
        kinds: list[StrategyKind] = ["ddp"]
        if dp > 1:
            kinds += ["zero1", "zero2", "zero3"]
            if topo.n_gpus > topo.gpus_per_node and topo.gpus_per_node // tp > 1:
                kinds.append("hybrid")
        for kind in kinds:
            for ckpt in (False, True):
                out.append(Strategy(kind=kind, tp=tp,
                                    sequence_parallel=sequence_parallel and tp > 1,
                                    activation_checkpointing=ckpt))
    return out


def evaluate(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy, opt: OptimizerSpec,
             st: Strategy, topo: Topology, gpu: GPUSpec, asm: Assumptions) -> Candidate:
    mem = memory_breakdown(cfg, w, prec, opt, st, topo, asm)
    tm = step_time(cfg, w, prec, st, topo, gpu, asm)
    return Candidate(st, mem, tm, fits(mem, gpu),
                     tokens_per_gpu_step=w.micro_batch * w.seq_len * w.grad_accum / st.tp)


@dataclass
class Plan:
    candidates: list[Candidate]  # sorted: fitting first, then by estimated throughput

    @property
    def recommended(self) -> Candidate | None:
        return next((c for c in self.candidates if c.fits), None)


def plan(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy, opt: OptimizerSpec,
         topo: Topology, gpu: GPUSpec, asm: Assumptions | None = None,
         max_tp: int | None = None) -> Plan:
    asm = asm or Assumptions()
    cands = [evaluate(cfg, w, prec, opt, st, topo, gpu, asm)
             for st in candidate_strategies(cfg, topo, max_tp)]

    def key(c: Candidate) -> tuple[int, float, tuple[int, int, int], float]:
        # 3 significant digits, so strategies whose difference is noise compare equal.
        return (0 if c.fits else 1, -float(f"{c.tokens_per_s_per_gpu:.3g}"), c.simplicity(),
                c.memory.total / GiB)

    cands.sort(key=key)
    return Plan(cands)
