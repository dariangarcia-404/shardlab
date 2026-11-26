"""Compare measured per-rank tensor bytes with :mod:`shardlab.model` predictions.

    python -m shardlab.validation.report [--raw results/raw] [--out results/cpu-gloo]

Writes ``validation.md`` (tables), ``validation.json`` (every number) and,
if matplotlib is available, ``loss_curves.png``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tabulate import tabulate

from shardlab.configs import TransformerConfig
from shardlab.model import OPTIMIZERS, PRECISIONS, Strategy, Topology, Workload, memory_breakdown

KIND = {"single": "ddp", "ddp": "ddp", "fsdp_no_shard": "ddp", "zero1": "zero1",
        "fsdp_grad_op": "zero2", "fsdp_full": "zero3", "fsdp_hybrid": "hybrid"}
QUANTITIES = ["params", "grads", "optimizer_states", "activations",
              "unsharded_params_after_forward"]
LABEL = {"params": "params", "grads": "grads", "optimizer_states": "optimizer states",
         "activations": "activations", "unsharded_params_after_forward": "unsharded@fwd"}
MiB = 2**20


def predict(rec: dict[str, Any]) -> dict[str, float]:
    a = rec["args"]
    m = {k: v for k, v in rec["model"].items() if k != "n_params"}
    cfg = TransformerConfig(**m)
    world = rec["world_size"]
    rows = a["micro_batch"] * (rec["data_world"] if a["strategy"] == "single" else 1)
    w = Workload(micro_batch=rows, seq_len=cfg.max_seq_len,
                 attention="flash" if a["attn"] == "sdpa" else "eager")
    prec = PRECISIONS["bf16-mixed" if a["precision"] == "bf16" else "fp32"]
    st = Strategy(kind=KIND[a["strategy"]], activation_checkpointing=a["ckpt"])  # type: ignore[arg-type]
    gpn = a["shard_size"] if a["strategy"] == "fsdp_hybrid" else world
    mb = memory_breakdown(cfg, w, prec, OPTIMIZERS["adamw"], st, Topology(world, gpn))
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
    s = f"{a['arch']} {a['strategy']}"
    tags = [t for t, on in (("ckpt", a["ckpt"]), ("sdpa", a["attn"] == "sdpa"),
                            ("bf16", a["precision"] == "bf16")) if on]
    return s + (" +" + "+".join(tags) if tags else "")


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
    peaks = [r["cuda_peak_allocated"] for r in rec["ranks"] if "cuda_peak_allocated" in r]
    if peaks:
        out["cuda_peak"] = {"measured_max_rank": max(peaks), "model_peak": pred["peak"]}
    return out


def reference_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    a = rec["args"]
    return (a["arch"], rec["data_world"], a["kv_heads"], a["steps"], a["seed"])


def loss_table(recs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    refs = {reference_key(r): r for r in recs
            if r["args"]["strategy"] == "single" and not r["args"]["ckpt"]
            and r["args"]["attn"] == "eager"}
    rows = []
    for r in recs:
        if r["args"]["strategy"] == "single":
            continue
        ref = refs.get(reference_key(r))
        if ref is None:
            continue
        d = [abs(x - y) for x, y in zip(r["losses"], ref["losses"], strict=True)]
        rows.append({"label": run_label(r), "world": r["world_size"], "steps": len(d),
                     "first_loss": r["losses"][0], "final_loss": r["losses"][-1],
                     "ref_final_loss": ref["losses"][-1], "max_abs_diff": max(d),
                     "mean_step_s": sum(r["step_seconds"][1:]) / max(1, len(d) - 1)})
    return rows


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
           and r["args"]["precision"] == "fp32"]
    if not sel:
        return False
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ref = next((r for r in sel if r["args"]["strategy"] == "single"), None)
    for r in sel:
        style = {"lw": 2.5, "color": "black", "zorder": 0} if r is ref else {"lw": 1}
        ax.plot(r["losses"], label=run_label(r), **style)
        if ref is not None and r is not ref:
            ax2.semilogy([max(abs(x - y), 1e-9) for x, y in zip(r["losses"], ref["losses"],
                                                                 strict=True)],
                         label=run_label(r), lw=1)
    ax.set_xlabel("step")
    ax.set_ylabel("loss (global mean)")
    ax.set_title("GPT, 4 ranks (gloo/CPU) vs single process")
    ax.legend(fontsize=7)
    ax2.set_xlabel("step")
    ax2.set_ylabel("|loss - single-process loss|")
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
    ap.add_argument("--max-error", type=float, default=0.01,
                    help="exit non-zero if any memory prediction is off by more than this")
    a = ap.parse_args(argv)
    recs = [json.loads(p.read_text()) for p in sorted(Path(a.raw).glob("*.json"))]
    if not recs:
        raise SystemExit(f"no results in {a.raw}")
    order = ["single", "ddp", "fsdp_no_shard", "zero1", "fsdp_grad_op", "fsdp_full",
             "fsdp_hybrid"]
    recs.sort(key=lambda r: (r["args"]["arch"], r["world_size"] if r["args"]["strategy"] != "single"
                             else r["data_world"], order.index(r["args"]["strategy"]),
                             r["args"]["ckpt"], r["args"]["attn"], r["args"]["precision"]))
    cmp = [compare(r) for r in recs]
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
        "buffers), not process RSS.",
        "",
    ]
    rows = [[c["label"], c["world"]] + [_fmt(c["quantities"][q]) for q in QUANTITIES]
            + [f"{c['worst_abs_error'] * 100:.3f}%"] for c in cmp]
    lines.append(tabulate(rows, headers=["run", "ranks"] + [LABEL[q] for q in QUANTITIES]
                          + ["worst |err|"], tablefmt="github", disable_numparse=True))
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
              "batch", ""]
    lrows = []
    for r in losses:
        tol = a.tolerance if "bf16" not in r["label"] else None
        verdict = ("pass" if r["max_abs_diff"] <= tol else "FAIL") if tol else "n/a (bf16)"
        lrows.append([r["label"], r["world"], r["steps"], f"{r['first_loss']:.4f}",
                      f"{r['final_loss']:.4f}", f"{r['max_abs_diff']:.2e}", verdict,
                      f"{r['mean_step_s'] * 1e3:.0f}"])
    lines.append(tabulate(lrows, headers=["run", "ranks", "steps", "loss[0]", "loss[-1]",
                                          "max abs diff", f"<= {a.tolerance:g}",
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
    bad = [r for r in losses if "bf16" not in r["label"] and r["max_abs_diff"] > a.tolerance]
    print(f"\nworst memory prediction error {worst * 100:.3f}%; "
          f"{len(bad)} fp32 run(s) outside loss tolerance")
    return 1 if bad or worst > a.max_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
