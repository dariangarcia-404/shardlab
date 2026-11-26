"""FLOP counts and a first-order step-time estimate.

FLOPs: a GEMM with ``P`` weights costs ``2*P`` FLOPs per token in forward and
twice that in backward (Kaplan et al., 2020; Narayanan et al., 2021), plus
attention's ``QK^T`` and ``AV`` products (``4*b*s^2*h`` per layer forward,
counted without exploiting causality). Full activation checkpointing replays
each layer's forward once more during backward.

Step time = compute / (peak * efficiency) + tensor-parallel communication
(on the critical path) + data-parallel communication. DP traffic overlaps with
backward in DDP/FSDP, so we report a lower bound (perfect overlap) and an
upper bound (no overlap) and rank strategies by the lower bound.
"""

from __future__ import annotations

from dataclasses import dataclass

from shardlab.configs import GPUSpec, TransformerConfig
from shardlab.model.comm import CommVolume, comm_time, comm_volume
from shardlab.model.memory import Topology
from shardlab.model.params import count_params
from shardlab.model.policy import Assumptions, PrecisionPolicy, Strategy, Workload


@dataclass
class StepFlops:
    model_flops: float  # 6*N*T-style useful work, per GPU per optimizer step
    hardware_flops: float  # including recomputation

    @property
    def recompute_overhead(self) -> float:
        return self.hardware_flops / self.model_flops - 1.0


def step_flops(cfg: TransformerConfig, w: Workload, st: Strategy) -> StepFlops:
    pc = count_params(cfg, 1)
    tokens = w.micro_batch * w.seq_len
    layer_fwd = 2 * pc.per_layer_matmul * tokens + 4 * w.micro_batch * w.seq_len**2 * cfg.hidden
    head_fwd = 2 * cfg.vocab_size * cfg.hidden * tokens
    fwd = cfg.n_layers * layer_fwd + head_fwd
    model = 3 * fwd
    hw = model + (cfg.n_layers * layer_fwd if st.activation_checkpointing else 0.0)
    # Per GPU: TP splits each micro-batch's work, gradient accumulation repeats it.
    scale = w.grad_accum / st.tp
    return StepFlops(model * scale, hw * scale)


@dataclass
class StepTime:
    compute_s: float
    tp_comm_s: float
    dp_comm_s: float
    comm: CommVolume
    flops: StepFlops

    @property
    def lower_s(self) -> float:
        """DP communication fully hidden behind compute."""
        return self.compute_s + self.tp_comm_s + max(0.0, self.dp_comm_s - self.compute_s)

    @property
    def upper_s(self) -> float:
        """No overlap at all."""
        return self.compute_s + self.tp_comm_s + self.dp_comm_s


def step_time(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy, st: Strategy,
              topo: Topology, gpu: GPUSpec, asm: Assumptions | None = None) -> StepTime:
    asm = asm or Assumptions()
    fl = step_flops(cfg, w, st)
    peak = (gpu.fp32_tflops if prec.param_bytes == 4 else gpu.bf16_tflops) * 1e12
    compute = fl.hardware_flops / (peak * asm.compute_efficiency)
    cv = comm_volume(cfg, w, prec, st, topo)
    ct = comm_time(cv, st, topo, gpu, asm)
    return StepTime(compute, ct["tp"], ct["dp"], cv, fl)
