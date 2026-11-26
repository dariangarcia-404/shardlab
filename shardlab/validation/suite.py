"""Run the validation matrix: one ``torchrun`` job per (strategy, world size, variant).

    python -m shardlab.validation.suite                 # full CPU/gloo matrix
    python -m shardlab.validation.suite --quick         # CI-sized subset
    python -m shardlab.validation.suite --backend nccl --max-world 8   # on a GPU box

Jobs run sequentially so at most ``--max-world`` processes exist at a time.
Afterwards run ``python -m shardlab.validation.report`` to build the tables.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field


@dataclass
class Job:
    strategy: str
    nproc: int
    extra: list[str] = field(default_factory=list)

    def argv(self) -> list[str]:
        return ["--strategy", self.strategy, *self.extra]


LLAMA = ["--arch", "llama", "--kv-heads", "2"]
# ~30M parameters, so the bytes are not dominated by small tensors.
MEDIUM = ["--layers", "8", "--hidden", "512", "--heads", "8", "--vocab", "8192",
          "--seq-len", "256", "--micro-batch", "2", "--steps", "10"]
# bf16 GEMMs have no fast path on many CPUs (~300x slower than fp32 on the
# reference machine), so bf16 jobs only run long enough to measure memory.
BF16 = ["--precision", "bf16", "--steps", "3"]
LLAMA_KV4 = ["--arch", "llama", "--kv-heads", "4"]  # TP=4 needs 4 | n_kv_heads


def tp_jobs(max_world: int) -> list[Job]:
    """Tensor (+ sequence) parallelism, alone and as a 2-D mesh with FSDP2."""
    jobs = [
        # references: one TP group processes one data-parallel batch
        Job("single", 1, []), Job("single", 1, ["--accum", "2"]),
        Job("single", 1, LLAMA), Job("single", 1, ["--accum", "2", *LLAMA]),
        Job("single", 1, LLAMA_KV4), Job("single", 1, ["--accum", "2", *LLAMA_KV4]),
        Job("single", 1, ["--ref-world", "2", *LLAMA]),
        Job("single", 1, ["--ref-world", "2", "--accum", "2", *LLAMA]),
        Job("tp", 2), Job("tp", 2, ["--sp"]), Job("tp", 2, ["--ckpt"]),
        Job("tp", 2, ["--sp", "--ckpt"]),
        Job("tp", 2, LLAMA), Job("tp", 2, ["--sp", *LLAMA]),
        Job("tp", 2, ["--sp", "--attn", "sdpa", *LLAMA]),
        Job("tp", 4), Job("tp", 4, ["--sp"]),
        Job("tp", 4, LLAMA_KV4), Job("tp", 4, ["--sp", *LLAMA_KV4]),
        Job("fsdp2_full", 4, ["--tp", "2"]), Job("fsdp2_full", 4, ["--tp", "2", "--sp"]),
        Job("fsdp2_grad_op", 4, ["--tp", "2", "--sp"]),
        Job("fsdp2_full", 4, ["--tp", "2", "--sp", "--ckpt"]),
        Job("fsdp2_full", 4, ["--tp", "2", "--sp", *LLAMA]),
        Job("fsdp2_full", 8, ["--tp", "2", "--sp"]), Job("fsdp2_full", 8, ["--tp", "4", "--sp"]),
    ]
    return [j for j in jobs if j.nproc <= max_world]


def matrix(quick: bool, max_world: int) -> list[Job]:
    jobs: list[Job] = []
    if quick:
        jobs += [Job("single", 1, ["--ref-world", "2"]), Job("single", 1, [])]
        jobs += [Job(s, 2) for s in ("ddp", "zero1", "fsdp_grad_op", "fsdp_full", "fsdp2_full")]
        jobs += [Job("tp", 2, ["--sp"])]
        return jobs
    for w in (2, 4, 8):
        if w <= max_world:
            jobs.append(Job("single", 1, ["--ref-world", str(w)]))
            # Noise floor: identical math, different fp32 summation order.
            jobs.append(Job("single", 1, ["--ref-world", str(w), "--accum", "2"]))
    for s in ("ddp", "zero1", "fsdp_no_shard", "fsdp_grad_op", "fsdp_full", "fsdp2_grad_op",
              "fsdp2_full"):
        jobs.append(Job(s, 2))
    for s in ("ddp", "zero1", "fsdp_no_shard", "fsdp_grad_op", "fsdp_full", "fsdp_hybrid",
              "fsdp2_grad_op", "fsdp2_full", "fsdp2_hybrid"):
        jobs.append(Job(s, 4))
    jobs += [
        Job("ddp", 4, ["--ckpt"]),
        Job("zero1", 4, ["--ckpt"]),
        Job("fsdp_full", 4, ["--ckpt"]),
        Job("fsdp_full", 4, ["--attn", "sdpa"]),
        Job("fsdp_full", 4, BF16),
        Job("fsdp_grad_op", 4, BF16),
        Job("fsdp2_full", 4, BF16),
        Job("fsdp2_full", 4, ["--ckpt"]),
        Job("single", 1, ["--ref-world", "4", *LLAMA]),
        Job("single", 1, ["--ref-world", "4", "--accum", "2", *LLAMA]),
        Job("ddp", 4, LLAMA),
        Job("zero1", 4, LLAMA),
        Job("fsdp_grad_op", 4, LLAMA),
        Job("fsdp_full", 4, LLAMA),
        Job("fsdp_full", 4, ["--ckpt", *LLAMA]),
        Job("fsdp_full", 4, ["--attn", "sdpa", *LLAMA]),
        Job("fsdp2_full", 4, LLAMA),
    ]
    jobs += [Job("single", 1, ["--ref-world", "4", *MEDIUM]),
             Job("ddp", 4, MEDIUM), Job("fsdp_grad_op", 4, MEDIUM), Job("fsdp_full", 4, MEDIUM),
             Job("fsdp2_full", 4, MEDIUM)]
    if max_world >= 8:
        jobs += [Job("zero1", 8), Job("fsdp_full", 8)]
    jobs += tp_jobs(max_world)
    return [j for j in jobs if j.nproc <= max_world]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", default="gloo", choices=["gloo", "nccl"])
    ap.add_argument("--max-world", type=int, default=8, help="never launch more ranks than this")
    ap.add_argument("--threads", type=int, default=None,
                    help="intra-op threads per rank (default: 8 // nproc, min 1)")
    ap.add_argument("--out", default="results/raw")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--only", default=None, help="substring filter on the job's argv")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip jobs whose result JSON already exists in --out")
    a, passthrough = ap.parse_known_args(argv)

    jobs = matrix(a.quick, a.max_world)
    if a.only:
        jobs = [j for j in jobs if a.only in " ".join([j.strategy, str(j.nproc), *j.extra])]
    if a.skip_existing:
        from pathlib import Path

        from shardlab.validation.train import parse_args, run_name

        def done(j: Job) -> bool:
            jargv = [*j.argv(), "--backend", a.backend, *passthrough]
            return (Path(a.out) / f"{run_name(parse_args(jargv), j.nproc)}.json").exists()

        jobs = [j for j in jobs if not done(j)]
    failures = 0
    for i, job in enumerate(jobs):
        threads = a.threads or max(1, 8 // job.nproc)
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", str(job.nproc),
               "--master-addr", "127.0.0.1", "--master-port", str(29600 + i % 200),
               "-m", "shardlab.validation.train", *job.argv(), "--backend", a.backend,
               "--out", a.out, *passthrough]
        if a.backend == "gloo":
            cmd += ["--threads", str(threads)]
        if a.steps and "--steps" not in job.extra:
            cmd += ["--steps", str(a.steps)]
        env = dict(os.environ, OMP_NUM_THREADS=str(threads))
        t0 = time.time()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        summary = [ln for ln in res.stdout.splitlines() if ln.startswith("[")]
        status = "ok" if res.returncode == 0 else f"FAILED ({res.returncode})"
        print(f"[{i + 1}/{len(jobs)}] {' '.join(job.argv())} x{job.nproc}: {status} "
              f"in {time.time() - t0:.0f}s", flush=True)
        for ln in summary:
            print("    " + ln, flush=True)
        if res.returncode != 0:
            failures += 1
            print(res.stderr[-3000:], file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
