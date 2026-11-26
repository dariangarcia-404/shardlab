"""``shardlab`` command line: ``plan``, ``explain``, ``models``, ``gpus``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from tabulate import tabulate

from shardlab.configs import GPUS, MODELS, get_gpu, get_model
from shardlab.model import (
    OPTIMIZERS,
    PRECISIONS,
    TORCH_NAME,
    Assumptions,
    GiB,
    Strategy,
    Topology,
    Workload,
    memory_breakdown,
    plan,
    step_time,
)
from shardlab.model.planner import Candidate


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--gpus", type=int, required=True, help="total number of GPUs")
    p.add_argument("--gpu", required=True, choices=sorted(GPUS))
    p.add_argument("--gpus-per-node", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None, help="default: model's max_seq_len")
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--precision", default="bf16-mixed", choices=sorted(PRECISIONS))
    p.add_argument("--optimizer", default="adamw", choices=sorted(OPTIMIZERS))
    p.add_argument("--attention", default="flash", choices=["flash", "eager"])
    p.add_argument("--dropout", action="store_true", help="count dropout masks")
    p.add_argument("--compute-efficiency", type=float, default=Assumptions.compute_efficiency)
    p.add_argument("--link-efficiency", type=float, default=Assumptions.link_efficiency)
    p.add_argument("--fragmentation", type=float, default=Assumptions.fragmentation)
    p.add_argument("--runtime-reserve-gib", type=float, default=Assumptions.runtime_reserve_gib)
    p.add_argument("--inter-node-GBps", type=float, default=None,
                   help="per-GPU NIC bandwidth override (GB/s)")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def _setup(a: argparse.Namespace):  # type: ignore[no-untyped-def]
    cfg = get_model(a.model)
    gpu = get_gpu(a.gpu)
    if a.gpus_per_node:
        gpu = gpu.with_(gpus_per_node=a.gpus_per_node)
    if a.inter_node_GBps:
        gpu = gpu.with_(inter_node_GBps=a.inter_node_GBps)
    w = Workload(micro_batch=a.micro_batch, seq_len=a.seq_len or cfg.max_seq_len,
                 grad_accum=a.grad_accum, attention=a.attention, dropout=a.dropout)
    asm = Assumptions(a.compute_efficiency, a.link_efficiency, a.fragmentation,
                      a.runtime_reserve_gib)
    topo = Topology(a.gpus, min(gpu.gpus_per_node, a.gpus))
    return cfg, gpu, w, PRECISIONS[a.precision], OPTIMIZERS[a.optimizer], asm, topo


def _row(c: Candidate) -> list[object]:
    m = c.memory.as_gib()
    t = c.time
    return [
        c.strategy.label(),
        f"{m['params']:.1f}",
        f"{m['grads']:.1f}",
        f"{m['optimizer (+master)']:.1f}",
        f"{m['activations']:.1f}",
        f"{m['temp buffers']:.1f}",
        f"{m['total']:.1f}",
        "yes" if c.fits else "no",
        f"{t.comm.total / 1e9:.1f}",
        f"{t.lower_s:.3g}-{t.upper_s:.3g}",
        f"{c.tokens_per_s_per_gpu:,.0f}",
    ]


HEADERS = ["strategy", "params", "grads", "optim", "acts", "temp", "total GiB", "fits",
           "comm GB/step", "step s (lo-hi)", "tok/s/GPU"]


def _candidate_json(c: Candidate) -> dict[str, object]:
    return {
        "strategy": c.strategy.label(),
        "torch": TORCH_NAME[c.strategy.kind],
        "tp": c.strategy.tp,
        "activation_checkpointing": c.strategy.activation_checkpointing,
        "fits": c.fits,
        "memory_gib": c.memory.as_gib(),
        "comm_bytes_per_step": c.time.comm.by_op(),
        "step_time_s": {"lower": c.time.lower_s, "upper": c.time.upper_s,
                        "compute": c.time.compute_s},
        "tokens_per_s_per_gpu": c.tokens_per_s_per_gpu,
    }


def cmd_plan(a: argparse.Namespace) -> int:
    cfg, gpu, w, prec, opt, asm, topo = _setup(a)
    p = plan(cfg, w, prec, opt, topo, gpu, asm, max_tp=a.max_tp)
    rec = p.recommended
    if a.json:
        print(json.dumps({"recommended": rec and _candidate_json(rec),
                          "candidates": [_candidate_json(c) for c in p.candidates]}, indent=2))
        return 0 if rec else 1
    from shardlab.model import count_params

    psi = count_params(cfg).total
    print(f"{cfg.name}: {psi / 1e9:.2f}B params | {a.gpus}x {gpu.name} "
          f"({gpu.memory_gib:g} GiB, {topo.n_nodes} node(s) of {topo.gpus_per_node}) | "
          f"{prec.name}, {opt.name}, seq {w.seq_len}, micro-batch {w.micro_batch}, "
          f"grad-accum {w.grad_accum}, {w.attention} attention")
    rows = p.candidates if a.all else [c for c in p.candidates if c.fits][: a.top]
    shown = {id(c) for c in rows}
    if not a.all:  # always show the non-sharded baselines for contrast
        rows += [c for c in p.candidates
                 if not c.fits and c.strategy.tp == 1 and id(c) not in shown
                 and not c.strategy.activation_checkpointing][:3]
    print(tabulate([_row(c) for c in rows], headers=HEADERS, tablefmt="github",
                   disable_numparse=True))
    print()
    if rec is None:
        smallest = min(p.candidates, key=lambda c: c.memory.total)
        print(f"Nothing fits. Smallest footprint: {smallest.strategy.label()} at "
              f"{smallest.memory.total / GiB:.1f} GiB per GPU. Try more GPUs, a shorter "
              "sequence, --optimizer adam8bit, or a smaller micro-batch.")
        return 1
    st = rec.strategy
    print(f"Recommended: {st.label()}  ->  {TORCH_NAME[st.kind]}"
          + (f", tensor parallel {st.tp}" + (" + sequence parallel" if st.sequence_parallel else "")
             if st.tp > 1 else "")
          + (", activation checkpointing" if st.activation_checkpointing else ""))
    print(f"  {rec.memory.total / GiB:.1f} of {gpu.memory_gib:g} GiB per GPU, "
          f"est. {rec.time.lower_s:.3g}-{rec.time.upper_s:.3g} s/step, "
          f"{rec.tokens_per_s_per_gpu:,.0f} tokens/s/GPU")
    print(f"Assumptions: {asm.compute_efficiency:.0%} of peak FLOP/s, {asm.link_efficiency:.0%} "
          f"of link bandwidth, {asm.fragmentation:.0%} fragmentation on dynamic memory, "
          f"{asm.runtime_reserve_gib:g} GiB runtime reserve. See docs/formulas.md.")
    return 0


def cmd_explain(a: argparse.Namespace) -> int:
    cfg, gpu, w, prec, opt, asm, topo = _setup(a)
    st = Strategy(kind=a.strategy, tp=a.tp, sequence_parallel=a.tp > 1 and not a.no_sp,
                  activation_checkpointing=a.ckpt)
    mb = memory_breakdown(cfg, w, prec, opt, st, topo, asm)
    tm = step_time(cfg, w, prec, st, topo, gpu, asm)
    if a.json:
        print(json.dumps({"memory_gib": mb.as_gib(), "activation_terms_bytes": mb.act.terms,
                          "comm_bytes": tm.comm.by_op(),
                          "step_time_s": [tm.lower_s, tm.upper_s]}, indent=2))
        return 0
    print(f"{cfg.name} | {st.label()} ({TORCH_NAME[st.kind]}) | {a.gpus}x {gpu.name} | "
          f"shard group {mb.shard_group}")
    rows = [
        ["parameters", mb.params / GiB],
        ["gradients", mb.grads / GiB],
        ["fp32 master weights", mb.master_params / GiB],
        ["optimizer states", mb.optimizer_states / GiB],
        ["activations (stored)", mb.act.stored / GiB],
        ["activations (recompute, transient)", mb.act.recompute / GiB],
        ["logits/loss (transient)", mb.act.logits_transient / GiB],
        ["unsharded params (transient)", mb.unsharded_params / GiB],
        ["unsharded grads (transient)", mb.unsharded_grads / GiB],
        ["fragmentation allowance", mb.fragmentation / GiB],
        ["runtime reserve", mb.runtime_reserve / GiB],
        ["TOTAL", mb.total / GiB],
    ]
    print(tabulate(rows, headers=["component", "GiB"], floatfmt=".3f", tablefmt="github"))
    print()
    print("Activation terms (stored):")
    print(tabulate([[k, v / GiB] for k, v in mb.act.terms.items()], headers=["tensor", "GiB"],
                   floatfmt=".3f", tablefmt="github"))
    print()
    print(tabulate([[c.op, c.group, c.group_size, c.calls, c.payload_bytes / 1e9,
                     c.wire_bytes / 1e9] for c in tm.comm.collectives],
                   headers=["collective", "group", "ranks", "calls/step", "payload GB",
                            "sent/rank GB"], floatfmt=".2f", tablefmt="github"))
    print(f"\ncompute {tm.compute_s:.3g} s, TP comm {tm.tp_comm_s:.3g} s, DP comm "
          f"{tm.dp_comm_s:.3g} s -> step {tm.lower_s:.3g}-{tm.upper_s:.3g} s "
          f"(recompute overhead {tm.flops.recompute_overhead:.0%})")
    return 0


def cmd_models(_: argparse.Namespace) -> int:
    from shardlab.model import count_params

    rows = [[c.name, c.arch, c.n_layers, c.hidden, c.n_heads, c.kv_heads, c.ffn_hidden,
             c.vocab_size, f"{count_params(c).total / 1e9:.3f}B"] for c in MODELS.values()]
    print(tabulate(rows, headers=["model", "arch", "L", "h", "a", "kv", "ffn", "V", "params"],
                   tablefmt="github"))
    return 0


def cmd_gpus(_: argparse.Namespace) -> int:
    rows = [[g.name, g.memory_gib, g.bf16_tflops, g.fp32_tflops, g.intra_node_GBps,
             g.inter_node_GBps, g.gpus_per_node] for g in GPUS.values()]
    print(tabulate(rows, headers=["gpu", "GiB", "bf16 TF", "fp32 TF", "intra GB/s",
                                  "inter GB/s", "per node"], tablefmt="github"))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="shardlab", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="rank strategies; recommend the fastest one that fits")
    _common(p)
    p.add_argument("--max-tp", type=int, default=None, help="cap tensor-parallel degree")
    p.add_argument("--top", type=int, default=8, help="fitting candidates to show")
    p.add_argument("--all", action="store_true", help="show every candidate")
    p.set_defaults(fn=cmd_plan)
    e = sub.add_parser("explain", help="full breakdown for one strategy")
    _common(e)
    e.add_argument("--strategy", default="zero3", choices=["ddp", "zero1", "zero2", "zero3",
                                                          "hybrid"])
    e.add_argument("--tp", type=int, default=1)
    e.add_argument("--no-sp", action="store_true", help="disable sequence parallelism")
    e.add_argument("--ckpt", action="store_true", help="activation checkpointing")
    e.set_defaults(fn=cmd_explain)
    sub.add_parser("models", help="list model presets").set_defaults(fn=cmd_models)
    sub.add_parser("gpus", help="list GPU presets").set_defaults(fn=cmd_gpus)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
