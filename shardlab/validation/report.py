"""Compare measured per-rank tensor bytes with :mod:`shardlab.model` predictions.

    python -m shardlab.validation.report [--raw results/raw] [--out results/cpu-gloo]

Writes ``validation.md`` (tables), ``validation.json`` (every number) and,
if matplotlib is available, ``loss_curves.png``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from shardlab.configs import TransformerConfig
from shardlab.model import (
    OPTIMIZERS,
    PRECISIONS,
    Strategy,
    Topology,
    Workload,
    comm_volume,
    memory_breakdown,
)
from shardlab.model.comm import ring_factor

KIND = {"single": "ddp", "ddp": "ddp", "fsdp_no_shard": "ddp", "zero1": "zero1",
        "fsdp_grad_op": "zero2", "fsdp_full": "zero3", "fsdp_hybrid": "hybrid",
        "fsdp2_grad_op": "zero2", "fsdp2_full": "zero3", "fsdp2_hybrid": "hybrid", "tp": "ddp"}
#: Collectives the model leaves out: gradient-norm reductions for clipping, i.e. scalars
#: (one per DTensor gradient; FSDP1 and ZeRO-1 reduce one), or FSDP2's vector of
#: per-tensor norms (one element per parameter tensor).
SCALAR_BYTES = 8


def param_tensor_count(cfg: TransformerConfig) -> int:
    import torch

    from shardlab.nn.gpt import GPT

    with torch.device("meta"):
        return len(list(GPT(cfg).parameters()))


def is_bookkeeping(c: dict[str, Any], n_tensors: int) -> bool:
    shape = c.get("shape", [])
    return bool(c["payload_bytes"] <= SCALAR_BYTES
                or (c["op"] == "all-reduce" and len(shape) == 1 and shape[0] == n_tensors))
QUANTITIES = ["params", "grads", "optimizer_states", "activations",
              "unsharded_params_after_forward"]
LABEL = {"params": "params", "grads": "grads", "optimizer_states": "optimizer states",
         "activations": "activations", "unsharded_params_after_forward": "unsharded@fwd"}
MiB = 2**20


def setup(rec: dict[str, Any]) -> tuple[TransformerConfig, Workload, Any, Strategy, Topology]:
    """The model inputs that describe a recorded run."""
    a = rec["args"]
    m = {k: v for k, v in rec["model"].items() if k != "n_params"}
    cfg = TransformerConfig(**m)
    world = rec["world_size"]
    rows = a["micro_batch"] * (rec["data_world"] if a["strategy"] == "single" else 1)
    w = Workload(micro_batch=rows, seq_len=cfg.max_seq_len,
                 attention="flash" if a["attn"] == "sdpa" else "eager")
    prec = PRECISIONS["bf16-mixed" if a["precision"] == "bf16" else "fp32"]
    if a["precision"] == "bf16":  # the harness reduces gradients in fp32 (reduce_dtype)
        prec = replace(prec, reduce_bytes=4)
    st = Strategy(kind=KIND[a["strategy"]], tp=int(rec.get("tp", 1)),  # type: ignore[arg-type]
                  sequence_parallel=bool(a.get("sp", False)),
                  activation_checkpointing=a["ckpt"])
    gpn = a["shard_size"] if a["strategy"].endswith("hybrid") else world
    return cfg, w, prec, st, Topology(world, gpn)


def predict(rec: dict[str, Any]) -> dict[str, float]:
    cfg, w, prec, st, topo = setup(rec)
    mb = memory_breakdown(cfg, w, prec, OPTIMIZERS["adamw"], st, topo)
    return {
        "params": mb.params,
        "grads": mb.grads,
        "optimizer_states": mb.optimizer_states + mb.master_params,
        "activations": mb.act.stored,
        "unsharded_params_after_forward": mb.detail.get("unsharded after forward", 0.0),
        # Conservative peak without the runtime reserve / fragmentation allowance,
        # comparable to torch.cuda.max_memory_allocated() (which excludes both).
        "peak": mb.total - mb.runtime_reserve - mb.fragmentation,
    }


def run_label(rec: dict[str, Any]) -> str:
    a = rec["args"]
    tp = int(rec.get("tp", 1))
    strategy = a["strategy"]
    if tp > 1:
        strategy = f"tp{tp}" if strategy == "tp" else f"{strategy} x tp{tp}"
    s = f"{a['arch']}{'-medium' if a['hidden'] >= 512 else ''} {strategy}"
    tags = [t for t, on in (("sp", a.get("sp", False)), ("ckpt", a["ckpt"]),
                            ("sdpa", a["attn"] == "sdpa"), ("bf16", a["precision"] == "bf16"))
            if on]
    return s + (" +" + "+".join(tags) if tags else "")


def group_kind(ranks: list[int], rec: dict[str, Any]) -> str:
    """Which of the model's process groups a measured collective ran on.

    Meshes are laid out with TP innermost (consecutive ranks), as are HSDP shard groups.
    """
    tp = int(rec.get("tp", 1))
    consecutive = ranks == list(range(ranks[0], ranks[0] + len(ranks)))
    if tp > 1 and len(ranks) == tp and consecutive:
        return "tp"
    if rec["args"]["strategy"].endswith("hybrid"):
        shard = rec["args"]["shard_size"]
        return "dp-intra" if len(ranks) == shard and consecutive else "dp-inter"
    return "dp"


def wire(op: str, payload: float, group_size: int) -> float:
    """Bytes one rank sends for a ring collective with this logical payload."""
    return (2.0 if op == "all-reduce" else 1.0) * ring_factor(group_size) * payload


def compare_comm(rec: dict[str, Any]) -> dict[str, Any] | None:
    """Per-rank bytes sent in one optimizer step, by (op, group): measured vs. model.

    Measured payloads come from every collective the rank issued during the measured
    step; both sides are converted to wire bytes with the same ring factor, so this
    checks payload sizes and call counts. Broadcasts (DDP's per-forward buffer sync and
    one-off bucket rebuild) and tiny bookkeeping reductions are reported separately.
    """
    if rec["world_size"] == 1 or not all("collectives" in r for r in rec["ranks"]):
        return None
    cfg, w, prec, st, topo = setup(rec)
    n_tensors = param_tensor_count(cfg)
    pred: dict[str, float] = {}
    for c in comm_volume(cfg, w, prec, st, topo).collectives:
        k = f"{c.op} {c.group}"
        pred[k] = pred.get(k, 0.0) + c.wire_bytes
    per_rank: list[dict[str, float]] = []
    other_bytes, other_calls = [], []
    for r in rec["ranks"]:
        meas: dict[str, float] = {}
        ob = oc = 0
        for c in r["collectives"]:
            n = len(c["ranks"])
            if c["op"] == "broadcast" or is_bookkeeping(c, n_tensors):
                ob += int(wire(c["op"], c["total_bytes"], n))
                oc += c["calls"]
                continue
            k = f"{c['op']} {group_kind(c['ranks'], rec)}"
            meas[k] = meas.get(k, 0.0) + wire(c["op"], c["total_bytes"], n)
        per_rank.append(meas)
        other_bytes.append(ob)
        other_calls.append(oc)
    keys = sorted(set(pred) | {k for m in per_rank for k in m})
    by_key = {}
    for k in keys:
        m = max(r.get(k, 0.0) for r in per_rank)
        p = pred.get(k, 0.0)
        by_key[k] = {"predicted": p, "measured_max_rank": m,
                     "rel_error": (m - p) / p if p else (0.0 if m == 0 else float("inf"))}
    tot_p = sum(pred.values())
    tot_m = max(sum(r.values()) for r in per_rank)
    return {"by_op_group": by_key, "predicted": tot_p, "measured_max_rank": tot_m,
            "rel_error": (tot_m - tot_p) / tot_p if tot_p else 0.0,
            "worst_abs_error": max(abs(v["rel_error"]) for v in by_key.values()),
            "unmodelled_bytes": max(other_bytes), "unmodelled_calls": max(other_calls)}


def compare(rec: dict[str, Any]) -> dict[str, Any]:
    pred = predict(rec)
    out: dict[str, Any] = {"name": rec["name"], "label": run_label(rec),
                           "world": rec["world_size"], "quantities": {}}
    for q in QUANTITIES:
        vals = [r[q] for r in rec["ranks"]]
        meas = max(vals)
        p = pred[q]
        err = (meas - p) / p if p else (0.0 if meas == 0 else float("inf"))
        out["quantities"][q] = {"predicted": p, "measured_max_rank": meas,
                                "measured_min_rank": min(vals), "rel_error": err}
    out["worst_abs_error"] = max(abs(v["rel_error"]) for v in out["quantities"].values())
    comm = compare_comm(rec)
    if comm is not None:
        out["comm"] = comm
    peaks = [r["cuda_peak_allocated"] for r in rec["ranks"] if "cuda_peak_allocated" in r]
    if peaks:
        out["cuda_peak"] = {"measured_max_rank": max(peaks), "model_peak": pred["peak"]}
    return out


def reference_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    a = rec["args"]
    dims = ("arch", "layers", "hidden", "heads", "kv_heads", "ffn", "vocab", "seq_len",
            "micro_batch", "steps", "seed", "lr", "clip")
    return (rec["data_world"], *(a[k] for k in dims))


def is_noise_floor(rec: dict[str, Any]) -> bool:
    """Single-process run with gradient accumulation: same math, other summation order."""
    return int(rec["args"].get("accum", 1)) > 1


def loss_table(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    refs = {reference_key(r): r for r in recs
            if r["args"]["strategy"] == "single" and not r["args"]["ckpt"]
            and r["args"]["attn"] == "eager" and not is_noise_floor(r)}
    rows: list[dict[str, Any]] = []
    for r in recs:
        if r["args"]["strategy"] == "single" and not is_noise_floor(r):
            continue
        ref = refs.get(reference_key(r))
        if ref is None:
            continue
        d = [abs(x - y) for x, y in zip(r["losses"], ref["losses"], strict=True)]
        label = run_label(r)
        if is_noise_floor(r):
            label = f"{r['args']['arch']} single, {r['args']['accum']}-way grad accum (noise floor)"
        rows.append({"label": label, "world": r["world_size"] if not is_noise_floor(r)
                     else r["data_world"], "steps": len(d), "noise_floor": is_noise_floor(r),
                     "first_loss": r["losses"][0], "final_loss": r["losses"][-1],
                     "ref_final_loss": ref["losses"][-1], "max_abs_diff": max(d),
                     "median_abs_diff": sorted(d)[len(d) // 2], "final_abs_diff": d[-1],
                     "mean_step_s": sum(r["step_seconds"][1:]) / max(1, len(d) - 1),
                     "key": reference_key(r)})
    floors = {row["key"]: row["max_abs_diff"] for row in rows if row["noise_floor"]}
    for row in rows:
        row["noise_floor_max"] = floors.get(row.pop("key"))
    return rows


def equivalent(row: dict[str, Any], tolerance: float, factor: float) -> bool:
    """Within an absolute tolerance, or within ``factor`` x the configuration's noise floor."""
    nf = row.get("noise_floor_max")
    return bool(row["max_abs_diff"] <= tolerance
                or (nf is not None and row["max_abs_diff"] <= factor * nf))


def _fmt_comm(q: dict[str, float] | None) -> str:
    if q is None:
        return ""
    m = q["measured_max_rank"]
    if q["predicted"] == 0:
        return f"{m / MiB:.3f} (unpredicted)" if m else ""
    return f"{m / MiB:.3f} ({q['rel_error'] * 100:+.3f}%)"


def _fmt(q: dict[str, float]) -> str:
    m = q["measured_max_rank"]
    if q["predicted"] == 0 and m == 0:
        return "0 (exact)"
    return f"{m / MiB:.3f} ({q['rel_error'] * 100:+.3f}%)"


def plot(recs: list[dict[str, Any]], path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return False
    sel = [r for r in recs if r["args"]["arch"] == "gpt2" and r["data_world"] == 4
           and r["args"]["precision"] == "fp32" and r["args"]["hidden"] < 512]
    if not sel:
        return False
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ref = next((r for r in sel if r["args"]["strategy"] == "single"
                and not is_noise_floor(r)), None)
    for r in sel:
        style: dict[str, Any] = ({"lw": 2.5, "color": "black", "zorder": 0} if r is ref
                                 else {"lw": 1})
        if is_noise_floor(r):
            style = {"lw": 1.5, "color": "grey", "ls": "--"}
        label = "single, 2-way grad accum (noise floor)" if is_noise_floor(r) else run_label(r)
        ax.plot(r["losses"], label=label, **style)
        if ref is not None and r is not ref:
            ax2.semilogy([max(abs(x - y), 1e-9) for x, y in zip(r["losses"], ref["losses"],
                                                                 strict=True)],
                         label=label, **{k: v for k, v in style.items() if k != "zorder"})
    ax.set_xlabel("step")
    ax.set_ylabel("loss (global mean)")
    ax.set_title("GPT, 4 ranks (gloo/CPU) vs single process")
    ax.legend(fontsize=6.5, loc="upper right", ncol=2)
    ax2.set_xlabel("step")
    ax2.set_ylabel("|loss diff| (exact match drawn at 1e-9)")
    ax2.set_title("deviation from single-process reference")
    ax2.axhline(1e-4, color="grey", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="results/raw")
    ap.add_argument("--out", default="results/cpu-gloo")
    ap.add_argument("--tolerance", type=float, default=1e-4,
                    help="max |loss diff| for fp32 runs to count as equivalent")
    ap.add_argument("--noise-factor", type=float, default=2.0,
                    help="...or at most this multiple of the noise-floor run's max |loss diff|")
    ap.add_argument("--max-error", type=float, default=0.01,
                    help="exit non-zero if any memory prediction is off by more than this")
    a = ap.parse_args(argv)
    recs = [json.loads(p.read_text()) for p in sorted(Path(a.raw).glob("*.json"))]
    if not recs:
        raise SystemExit(f"no results in {a.raw}")
    order = ["single", "ddp", "fsdp_no_shard", "zero1", "fsdp_grad_op", "fsdp_full",
             "fsdp_hybrid", "fsdp2_grad_op", "fsdp2_full", "fsdp2_hybrid", "tp"]
    recs.sort(key=lambda r: (r["args"]["arch"], r["world_size"] if r["args"]["strategy"] != "single"
                             else r["data_world"], int(r.get("tp", 1)),
                             order.index(r["args"]["strategy"]), bool(r["args"].get("sp")),
                             r["args"]["ckpt"], r["args"]["attn"], r["args"]["precision"],
                             r["args"].get("kv_heads") or 0))
    cmp = [compare(r) for r in recs if not is_noise_floor(r)]
    losses = loss_table(recs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    host = recs[0]["host"]
    lines = [
        "# Validation results",
        "",
        f"Backend `{recs[0]['backend']}` on `{recs[0]['device']}`, torch {recs[0]['torch']}, "
        f"{host['platform']} ({host['cpus']} CPUs). Generated by "
        "`python -m shardlab.validation.report` from the JSON files in `results/raw/`.",
        "",
        "## Memory: measured per-rank tensor bytes vs. `shardlab.model`",
        "",
        "Each cell is the largest value over ranks in MiB, with the model's relative error. "
        "Bytes are measured by summing unique tensor storages (parameters / FlatParameter "
        "shards, `.grad`, optimizer state, tensors saved for backward, FSDP's all-gathered "
        "buffers), not process RSS. The non-zero errors are understood: FSDP2 and the "
        "optimizer keep one 4-byte `step` counter per parameter tensor (unmodelled), and on "
        "CPU a bf16 LayerNorm stores its mean/rstd in bf16 where the model assumes CUDA's "
        "fp32 (-0.082% is exactly that difference). Tensor-parallel runs (`tpN`, `x tpN` = "
        "2-D mesh with FSDP2 over the remaining ranks) use `parallelize_module`; `+sp` is "
        "sequence parallelism.",
        "",
    ]
    rows = [[c["label"], c["world"]] + [_fmt(c["quantities"][q]) for q in QUANTITIES]
            + [f"{c['worst_abs_error'] * 100:.3f}%"] for c in cmp]
    lines.append(tabulate(rows, headers=["run", "ranks"] + [LABEL[q] for q in QUANTITIES]
                          + ["worst |err|"], tablefmt="github", disable_numparse=True))
    comm = [c for c in cmp if "comm" in c]
    if comm:
        lines += ["", "## Communication: measured bytes per rank per step vs. `shardlab.model`",
                  "",
                  "Every collective issued during the measured step (forward, backward, "
                  "clipping, optimizer) is recorded by a `TorchDispatchMode` that sees both "
                  "`torch.distributed` ops (DDP's reducer, FSDP1/2, ZeRO-1) and DTensor's "
                  "functional collectives (tensor parallelism). Each call's logical payload "
                  "is turned into bytes sent per rank with the ring factor the model uses "
                  "(all-reduce 2(n-1)/n, all-gather / reduce-scatter (n-1)/n), so the "
                  "comparison checks payload sizes, call counts and process groups. Cells "
                  "are MiB sent by the busiest rank with the model's relative error. "
                  "*unmodelled* is everything left out on purpose: broadcasts (DDP re-sends "
                  "module buffers, here the causal masks, every forward) and the gradient-"
                  "norm reductions for clipping (scalars, or FSDP2's vector of per-tensor "
                  "norms).",
                  ""]
        groups = sorted({k for c in comm for k in c["comm"]["by_op_group"]},
                        key=lambda k: (k.split()[1], k.split()[0]))
        crows = []
        for c in comm:
            cc = c["comm"]
            cells = [_fmt_comm(cc["by_op_group"].get(k)) for k in groups]
            crows.append([c["label"], c["world"], *cells,
                          f"{cc['measured_max_rank'] / MiB:.3f}",
                          f"{cc['worst_abs_error'] * 100:.3f}%",
                          f"{cc['unmodelled_bytes'] / 1024:.1f} KiB / {cc['unmodelled_calls']}"])
        lines.append(tabulate(crows, headers=["run", "ranks", *groups, "total MiB",
                                              "worst \\|err\\|", "unmodelled (calls)"],
                              tablefmt="github", disable_numparse=True))
    cuda = [c for c in cmp if "cuda_peak" in c]
    if cuda:
        lines += ["", "### CUDA peak allocated vs. model peak (informational)", "",
                  "The model's peak assumes every transient coincides, so it should be an upper "
                  "bound; it excludes the fragmentation allowance and runtime reserve, as "
                  "`max_memory_allocated` does.", ""]
        crow = [[c["label"], c["world"], f"{c['cuda_peak']['measured_max_rank'] / MiB:.1f}",
                 f"{c['cuda_peak']['model_peak'] / MiB:.1f}",
                 f"{c['cuda_peak']['measured_max_rank'] / c['cuda_peak']['model_peak']:.2f}"]
                for c in cuda]
        lines.append(tabulate(crow, headers=["run", "ranks", "measured MiB", "model MiB",
                                             "ratio"], tablefmt="github",
                              disable_numparse=True))
    lines += ["", "## Numerical equivalence: loss vs. single-process training on the same global "
              "batch", "",
              "Every run uses the same seed, initial weights and synthetic batches; each rank "
              "takes its slice of the global batch. `|diff|` is the absolute difference of the "
              "global mean loss from the single-process run at each step. The *noise floor* "
              "rows are the single-process run itself with 2-way gradient accumulation: "
              "mathematically identical, so their deviation is pure fp32 summation-order "
              "noise, amplified by the training dynamics (a loss spike makes it jump; it "
              f"does not grow over time). A run passes if its max \\|diff\\| is "
              f"<= {a.tolerance:g}, or <= {a.noise_factor:g}x the noise floor of the same "
              "configuration.", ""]
    lrows = []
    for r in losses:
        nf = r["noise_floor_max"]
        ratio = "" if r["noise_floor"] or not nf else f"{r['max_abs_diff'] / nf:.1f}x"
        verdict = ("(reference)" if r["noise_floor"] else
                   "pass" if equivalent(r, a.tolerance, a.noise_factor) else "FAIL")
        lrows.append([r["label"], r["world"], r["steps"], f"{r['first_loss']:.4f}",
                      f"{r['final_loss']:.4f}", f"{r['max_abs_diff']:.1e}",
                      f"{r['median_abs_diff']:.1e}", f"{r['final_abs_diff']:.1e}", ratio,
                      verdict, f"{r['mean_step_s'] * 1e3:.0f}"])
    lines.append(tabulate(lrows, headers=["run", "ranks", "steps", "loss[0]", "loss[-1]",
                                          "max \\|diff\\|", "median", "final",
                                          "max / noise floor", "equivalent",
                                          "ms/step (CPU)"],
                          tablefmt="github", disable_numparse=True))
    lines += ["", "CPU step times are for reference only; they say nothing about GPU "
              "throughput.", ""]
    if plot(recs, out / "loss_curves.png"):
        lines += ["![loss curves](loss_curves.png)", ""]
    (out / "validation.md").write_text("\n".join(lines))
    (out / "validation.json").write_text(json.dumps({"memory": cmp, "loss": losses}, indent=1))
    print("\n".join(lines))
    worst = max(c["worst_abs_error"] for c in cmp)
    worst_comm = max((c["comm"]["worst_abs_error"] for c in comm), default=0.0)
    bad = [r for r in losses
           if not r["noise_floor"] and not equivalent(r, a.tolerance, a.noise_factor)]
    print(f"\nworst memory prediction error {worst * 100:.3f}%; worst communication "
          f"prediction error {worst_comm * 100:.3f}% ({len(comm)} runs); "
          f"{len(bad)} fp32 run(s) outside loss tolerance")
    return 1 if bad or worst > a.max_error or worst_comm > a.max_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
