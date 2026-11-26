"""Train a small GPT under DDP / ZeRO-1 / FSDP / tensor parallelism and record what each
rank allocates and sends.

Launch with torchrun, e.g.::

    torchrun --nproc-per-node 4 -m shardlab.validation.train --strategy fsdp_full
    torchrun --nproc-per-node 2 -m shardlab.validation.train --strategy tp --sp
    torchrun --nproc-per-node 4 -m shardlab.validation.train --strategy fsdp2_full --tp 2
    torchrun --nproc-per-node 8 -m shardlab.validation.train --strategy fsdp_full \\
        --backend nccl  # same script on GPUs

Rank 0 writes ``<out>/<run>.json`` with per-rank tensor-byte measurements, every
collective issued during the measured step (op, process group, payload bytes), the
global loss curve and step times. ``shardlab.validation.report`` compares
those measurements against :mod:`shardlab.model`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from shardlab.configs import TransformerConfig
from shardlab.dist import init_from_env
from shardlab.nn.gpt import GPT, Block
from shardlab.validation import measure
from shardlab.zero.zero1 import Zero1Optimizer

STRATEGIES = ["single", "ddp", "zero1", "fsdp_no_shard", "fsdp_grad_op", "fsdp_full",
              "fsdp_hybrid", "fsdp2_grad_op", "fsdp2_full", "fsdp2_hybrid", "tp"]
#: Strategies that compose with ``--tp`` (``tp`` alone is pure tensor parallelism).
TP_STRATEGIES = ("tp", "fsdp2_grad_op", "fsdp2_full")


class MarkovTokens:
    """Synthetic, learnable token stream: an order-1 Markov chain with sparse transitions.

    Each token has ``branching`` possible successors, so the achievable loss is
    ``ln(branching)`` while the initial loss is about ``ln(vocab)``. Batches are a
    pure function of (seed, step), so every strategy sees identical data.
    """

    def __init__(self, vocab: int, seed: int, branching: int = 4) -> None:
        g = torch.Generator().manual_seed(seed)
        self.vocab, self.branching, self.seed = vocab, branching, seed
        self.table = torch.randint(0, vocab, (vocab, branching), generator=g)

    def batch(self, step: int, rows: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + step)
        x = torch.empty(rows, seq_len + 1, dtype=torch.long)
        x[:, 0] = torch.randint(0, self.vocab, (rows,), generator=g)
        pick = torch.randint(0, self.branching, (rows, seq_len), generator=g)
        for t in range(seq_len):
            x[:, t + 1] = self.table[x[:, t], pick[:, t]]
        return x[:, :-1], x[:, 1:]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", choices=STRATEGIES, required=True)
    p.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    p.add_argument("--arch", choices=["gpt2", "llama"], default="gpt2")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=None)
    p.add_argument("--ffn", type=int, default=None, help="default 4h (gpt2) / 8h/3 rounded (llama)")
    p.add_argument("--vocab", type=int, default=512)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--micro-batch", type=int, default=4, help="per rank")
    p.add_argument("--ref-world", type=int, default=None,
                   help="for --strategy single: emulate this many ranks' global batch")
    p.add_argument("--accum", type=int, default=1,
                   help="for --strategy single: split the batch into this many gradient-"
                        "accumulation micro-steps (same math, different fp32 summation order)")
    p.add_argument("--tp", type=int, default=1,
                   help="tensor-parallel degree (strategy tp: default all ranks; fsdp2_*: "
                        "2-D mesh of world/tp FSDP ranks x tp TP ranks)")
    p.add_argument("--sp", action="store_true", help="sequence parallelism (with --tp)")
    p.add_argument("--shard-size", type=int, default=2,
                   help="fsdp_hybrid: ranks per shard group (a 'node')")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--measure-step", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=1.0, help="0 disables clipping")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", action="store_true", help="activation checkpointing per block")
    p.add_argument("--attn", choices=["eager", "sdpa"], default="eager")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32",
                   help="bf16 = FSDP MixedPrecision(param_dtype=bf16, reduce_dtype=fp32)")
    p.add_argument("--threads", type=int, default=None, help="torch intra-op threads per rank")
    p.add_argument("--out", default="results/raw")
    p.add_argument("--name", default=None)
    return p.parse_args(argv)


def model_config(a: argparse.Namespace) -> TransformerConfig:
    if a.ffn:
        ffn = a.ffn
    elif a.arch == "gpt2":
        ffn = 4 * a.hidden
    else:
        ffn = 64 * round(8 * a.hidden / 3 / 64)
    return TransformerConfig(name=f"validation-{a.arch}", arch=a.arch, n_layers=a.layers,
                             hidden=a.hidden, n_heads=a.heads, vocab_size=a.vocab,
                             ffn_hidden=ffn, n_kv_heads=a.kv_heads, max_seq_len=a.seq_len)


def tp_degree(a: argparse.Namespace, world: int) -> int:
    return world if a.strategy == "tp" and a.tp == 1 else int(a.tp)


def run_name(a: argparse.Namespace, world: int) -> str:
    if a.name:
        return str(a.name)
    parts = [a.arch, a.strategy, f"w{a.ref_world or world}"]
    if a.strategy in TP_STRATEGIES and tp_degree(a, world) > 1:
        parts.append(f"tp{tp_degree(a, world)}" + ("sp" if a.sp else ""))
    defaults = parse_args(["--strategy", a.strategy])
    short = {"layers": "L", "hidden": "h", "heads": "a", "kv_heads": "kv", "ffn": "f",
             "vocab": "V", "seq_len": "s", "micro_batch": "b"}
    parts += [f"{c}{getattr(a, k)}" for k, c in short.items()
              if getattr(a, k) != getattr(defaults, k)]
    if a.ckpt:
        parts.append("ckpt")
    if a.attn != "eager":
        parts.append(a.attn)
    if a.precision != "fp32":
        parts.append(a.precision)
    if a.accum > 1:
        parts.append(f"acc{a.accum}")
    if a.backend != "gloo":
        parts.append(a.backend)
    return "-".join(parts)


def wrap(model: nn.Module, a: argparse.Namespace, device: torch.device, world: int
         ) -> tuple[nn.Module, Any]:
    """Apply the parallelism strategy; return (model, optimizer)."""
    opt_kw: dict[str, Any] = {"lr": a.lr, "betas": (0.9, 0.95), "weight_decay": 0.1,
                              "foreach": False}
    s = a.strategy
    if s == "single":
        return model, torch.optim.AdamW(model.parameters(), **opt_kw)
    if s == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        ddp = DDP(model, device_ids=[device] if device.type == "cuda" else None,
                  gradient_as_bucket_view=True)
        return ddp, torch.optim.AdamW(ddp.parameters(), **opt_kw)
    if s == "zero1":
        return model, Zero1Optimizer(model.parameters(), torch.optim.AdamW,
                                     max_grad_norm=a.clip or None, **opt_kw)
    if s == "tp" or (s.startswith("fsdp2") and a.tp > 1):
        return _wrap_tp(model, a, device, world), torch.optim.AdamW(model.parameters(), **opt_kw)
    if s.startswith("fsdp2"):
        return _wrap_fsdp2(model, a, device, world), torch.optim.AdamW(model.parameters(),
                                                                         **opt_kw)

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import ModuleWrapPolicy

    strategy = {
        "fsdp_no_shard": ShardingStrategy.NO_SHARD,
        "fsdp_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "fsdp_full": ShardingStrategy.FULL_SHARD,
        "fsdp_hybrid": ShardingStrategy.HYBRID_SHARD,
    }[s]
    kw: dict[str, Any] = {}
    if s == "fsdp_hybrid":
        from torch.distributed.device_mesh import init_device_mesh

        if world % a.shard_size:
            raise SystemExit(f"--shard-size {a.shard_size} must divide world size {world}")
        kw["device_mesh"] = init_device_mesh(device.type, (world // a.shard_size, a.shard_size),
                                             mesh_dim_names=("replicate", "shard"))
    if a.precision == "bf16":
        kw["mixed_precision"] = MixedPrecision(param_dtype=torch.bfloat16,
                                               reduce_dtype=torch.float32,
                                               buffer_dtype=torch.bfloat16)
    fsdp = FSDP(model, sharding_strategy=strategy, auto_wrap_policy=ModuleWrapPolicy({Block}),
                device_id=device, use_orig_params=False, limit_all_gathers=True, **kw)
    return fsdp, torch.optim.AdamW(fsdp.parameters(), **opt_kw)


def _wrap_fsdp2(model: nn.Module, a: argparse.Namespace, device: torch.device, world: int
                ) -> nn.Module:
    """FSDP2 (``fully_shard``): per-parameter DTensor sharding, one group per block."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    if a.strategy == "fsdp2_hybrid":  # HSDP: replicate across "nodes", shard within
        if world % a.shard_size:
            raise SystemExit(f"--shard-size {a.shard_size} must divide world size {world}")
        mesh = init_device_mesh(device.type, (world // a.shard_size, a.shard_size),
                                mesh_dim_names=("replicate", "shard"))
    else:  # explicit mesh: the default one picks MPS on macOS
        mesh = init_device_mesh(device.type, (world,))
    kw: dict[str, Any] = {"mesh": mesh}
    if a.precision == "bf16":
        kw["mp_policy"] = MixedPrecisionPolicy(param_dtype=torch.bfloat16,
                                               reduce_dtype=torch.float32)
        for buf in model.buffers():  # FSDP2 does not cast buffers (e.g. RoPE tables)
            if buf.is_floating_point():
                buf.data = buf.data.to(torch.bfloat16)
    grad_op = a.strategy == "fsdp2_grad_op"
    for blk in model.blocks:  # type: ignore[union-attr]
        fully_shard(blk, reshard_after_forward=not grad_op, **kw)
    # Root: the default (None) keeps it unsharded after forward, like FSDP1's root;
    # passing True explicitly would reshard it and re-gather at the start of backward.
    fully_shard(model, reshard_after_forward=False if grad_op else None, **kw)
    return model


def _permute_fused_qkv(lin: nn.Linear, cfg: TransformerConfig, tp: int) -> None:
    """Reorder GPT-2's fused QKV rows from [Q; K; V] to [Q_0; K_0; V_0; Q_1; ...].

    ``ColwiseParallel`` gives rank r the r-th contiguous block of output rows, so with
    this per-rank layout (Megatron-LM's) each rank gets its own heads of Q, K and V. It
    is a fixed permutation of the same initial weights, so the computation is unchanged.
    """
    d = cfg.head_dim
    q, kv = cfg.n_heads * d // tp, cfg.kv_heads * d // tp
    offs = (0, cfg.n_heads * d, (cfg.n_heads + cfg.kv_heads) * d)
    idx = [torch.arange(o + r * w, o + (r + 1) * w)
           for r in range(tp) for o, w in zip(offs, (q, kv, kv), strict=True)]
    perm = torch.cat(idx).to(lin.weight.device)
    with torch.no_grad():
        lin.weight.copy_(lin.weight[perm])
        if lin.bias is not None:
            lin.bias.copy_(lin.bias[perm])


def _apply_tp(model: GPT, mesh: Any, sp: bool) -> None:
    """Megatron-style tensor (and optionally sequence) parallelism with DTensor.

    Q/K/V and the first MLP GEMM(s) are column-parallel, the attention output projection
    and the last MLP GEMM row-parallel; the embedding (and the untied LM head) are split
    along the vocabulary and the loss is vocab-parallel (``loss_parallel``). With SP the
    norms run on sequence shards: all-gather before attention/MLP, reduce-scatter after.
    """
    from torch.distributed.tensor import DTensor, Replicate, Shard
    from torch.distributed.tensor.parallel import (
        ColwiseParallel,
        PrepareModuleInput,
        PrepareModuleOutput,
        RowwiseParallel,
        SequenceParallel,
        parallelize_module,
    )

    cfg = model.cfg
    t = mesh.size()
    resid = Shard(1) if sp else Replicate()  # layout of the residual stream
    gpt2 = cfg.arch == "gpt2"
    # GPT-2 adds learned positions to the full sequence, so its embedding is all-reduced
    # and then split along the sequence (as in Megatron-LM); Llama reduce-scatters.
    emb_out = Replicate() if gpt2 else resid
    top: dict[str, Any] = {"tok_emb": RowwiseParallel(input_layouts=Replicate(),
                                                      output_layouts=emb_out)}
    if model.lm_head is not None:
        top["lm_head"] = ColwiseParallel(input_layouts=Replicate(), output_layouts=Shard(-1),
                                         use_local_output=False)
    if sp:
        top["norm_f"] = SequenceParallel()
    parallelize_module(model, mesh, top)
    for blk in model.blocks:
        if gpt2:
            _permute_fused_qkv(blk.attn.qkv, cfg, t)  # type: ignore[union-attr,arg-type]
        col = ["attn.qkv", "mlp.fc1"] if gpt2 else ["attn.wq", "attn.wk", "attn.wv",
                                                     "mlp.w1", "mlp.w3"]
        plan: dict[str, Any] = {n: ColwiseParallel() for n in col}
        plan["attn.proj"] = RowwiseParallel(output_layouts=resid)
        plan["mlp.fc2" if gpt2 else "mlp.w2"] = RowwiseParallel(output_layouts=resid)
        if sp:
            plan["norm1"] = plan["norm2"] = SequenceParallel()
        # Hand attention and the MLP one replicated DTensor (all-gathered under SP), so the
        # input gradients of all their column-parallel GEMMs (Q, K, V; W1, W3) are summed
        # as Partial first and reduced once: one all-reduce (reduce-scatter under SP). With
        # use_local_output=True each GEMM re-wraps a plain tensor and reduces its own input
        # gradient: 5 all-reduces per Llama layer instead of 2, and under SP all-reduces
        # instead of reduce-scatters.
        plan["attn"] = plan["mlp"] = PrepareModuleInput(
            input_layouts=(resid,), desired_input_layouts=(Replicate(),),
            use_local_output=False)
        parallelize_module(blk, mesh, plan)

    if sp and gpt2:  # full replicated sequence -> this rank's sequence chunk (no comm)
        parallelize_module(model, mesh, {"embed_out": PrepareModuleOutput(
            output_layouts=Replicate(), desired_output_layouts=Shard(1),
            use_local_output=True)})

    def head_input(_m: nn.Module, _args: Any, out: Any) -> Any:
        # The LM head consumes the replicated final hidden state (all-gathered under SP).
        if isinstance(out, DTensor):
            return out.redistribute(mesh, [Replicate()])
        return DTensor.from_local(out, mesh, [Replicate()], run_check=False)

    model.norm_f.register_forward_hook(head_input)


def _wrap_tp(model: nn.Module, a: argparse.Namespace, device: torch.device, world: int
             ) -> nn.Module:
    """``tp``: pure tensor parallelism; ``fsdp2_* --tp T``: 2-D mesh, FSDP2 over (world/T)."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    tp = tp_degree(a, world)
    if world % tp:
        raise SystemExit(f"--tp {tp} must divide world size {world}")
    if a.strategy == "tp" and tp != world:
        raise SystemExit("--strategy tp uses every rank for TP; combine with fsdp2_* for DP")
    mesh = init_device_mesh(device.type, (world // tp, tp), mesh_dim_names=("dp", "tp"))
    _apply_tp(model, mesh["tp"], a.sp)  # type: ignore[arg-type]
    if a.strategy.startswith("fsdp2"):
        grad_op = a.strategy == "fsdp2_grad_op"
        for blk in model.blocks:  # type: ignore[union-attr]
            fully_shard(blk, mesh=mesh["dp"], reshard_after_forward=not grad_op)
        fully_shard(model, mesh=mesh["dp"], reshard_after_forward=False if grad_op else None)
    return model


def reconcile_tp_grads(model: nn.Module) -> None:
    """Give every DTensor gradient its parameter's placement, as FSDP2 does after backward.

    Two gradients come out of backward in another layout (torch 2.15): under SP the norm
    weights' gradients are ``Partial`` (each rank summed over its own sequence shard; left
    alone, every later use, i.e. the norm in clipping and three AdamW ops, all-reduces them
    again), and the vocab-parallel embedding's gradient is a replicated full-vocabulary
    ``V x h`` tensor. Here: one all-reduce per Partial gradient; re-sharding is local.
    """
    from torch.distributed.tensor import DTensor

    for p in model.parameters():
        g = p.grad
        if isinstance(p, DTensor) and isinstance(g, DTensor) and g.placements != p.placements:
            p.grad = g.redistribute(g.device_mesh, p.placements)


def clip_grad_norm_dtensor(params: list[nn.Parameter], max_norm: float) -> float:
    """Global-norm gradient clipping for a mix of DTensor (TP/FSDP2) and plain gradients.

    ``torch.nn.utils.clip_grad_norm_`` stacks per-tensor norms, which fails when the
    gradients live on different meshes (TP-sharded vs. replicated parameters). Each
    norm here is reduced over the ranks that shard its tensor, then summed locally.
    """
    from torch.distributed.tensor import DTensor

    grads = [p.grad for p in params if p.grad is not None]
    sq = torch.zeros((), dtype=torch.float32)
    for g in grads:
        n = torch.linalg.vector_norm(g, dtype=torch.float32)
        if isinstance(n, DTensor):
            n = n.full_tensor()
        sq += n * n
    total = float(sq.sqrt())
    coef = min(1.0, max_norm / (total + 1e-6))
    for g in grads:
        g.mul_(coef)
    return total


def main(argv: list[str] | None = None) -> None:
    a = parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    rank, world, device = init_from_env(a.backend)
    if a.strategy == "single" and world != 1:
        raise SystemExit("--strategy single runs on one process")
    if a.accum > 1 and (a.strategy != "single" or (a.micro_batch * (a.ref_world or 1)) % a.accum):
        raise SystemExit("--accum is for --strategy single and must divide the batch")
    if a.precision == "bf16" and not a.strategy.startswith("fsdp"):
        raise SystemExit("--precision bf16 is implemented via FSDP MixedPrecision only")
    tp = tp_degree(a, world) if a.strategy in TP_STRATEGIES else 1
    if (a.tp > 1 or a.sp) and a.strategy not in TP_STRATEGIES:
        raise SystemExit(f"--tp/--sp work with --strategy {', '.join(TP_STRATEGIES)}")
    if a.sp and tp == 1:
        raise SystemExit("--sp needs tensor parallelism (--tp > 1)")
    if tp > 1 and a.precision != "fp32":
        raise SystemExit("--tp is validated in fp32 only")
    cfg = model_config(a)
    # global batch = micro_batch * data_world; the ranks of one TP group share a batch
    data_world = a.ref_world or world // tp
    dp_rank = rank // tp
    rows = a.micro_batch * (data_world if a.strategy == "single" else 1)

    torch.manual_seed(a.seed)  # identical initialisation on every rank
    net = GPT(cfg, attn_impl=a.attn, activation_checkpointing=a.ckpt).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    model, opt = wrap(net, a, device, world)
    model.train()
    data = MarkovTokens(cfg.vocab_size, a.seed)
    tracker = measure.SavedTensorTracker(model)
    if tp > 1:
        from torch.distributed.tensor.parallel import loss_parallel

        loss_ctx: Any = loss_parallel  # vocab-parallel cross-entropy, forward and backward
    else:
        loss_ctx = nullcontext

    losses: list[float] = []
    step_s: list[float] = []
    meas: dict[str, Any] = {}
    for step in range(a.steps):
        x_all, y_all = data.batch(step, a.micro_batch * data_world, cfg.max_seq_len)
        lo = 0 if a.strategy == "single" else dp_rank * a.micro_batch
        # contiguous copies: a view would pin the whole global batch's storage
        x = x_all[lo:lo + rows].contiguous().to(device)
        y = y_all[lo:lo + rows].contiguous().to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        measuring = step == a.measure_step
        # Every collective of the measured step (forward, backward, clipping, optimizer).
        comm = measure.CollectiveCounter() if measuring else None
        with comm or nullcontext():
            opt.zero_grad()
            if a.accum > 1:  # noise-floor reference: identical math, other summation order
                for xc, yc in zip(x.chunk(a.accum), y.chunk(a.accum), strict=True):
                    (model(xc, yc) / a.accum).backward()
                with torch.no_grad():
                    loss = model(x, y)
            else:
                with loss_ctx(), tracker.track() if measuring else nullcontext():
                    loss = model(x, y)
            if measuring:
                meas["activations"] = tracker.total_bytes
                meas["activations_by_dtype"] = dict(tracker.by_dtype)
                meas["unsharded_params_after_forward"] = measure.fsdp_unsharded_param_bytes(
                    model)
            if a.accum == 1:
                with loss_ctx():
                    loss.backward()
            if a.strategy == "tp":  # FSDP2 does the same for its TP-sharded parameters
                reconcile_tp_grads(model)
            if a.strategy == "zero1":
                opt.step()
            else:
                if a.clip:
                    fsdp_clip = getattr(model, "clip_grad_norm_", None)
                    if callable(fsdp_clip):
                        fsdp_clip(a.clip)  # FSDP1: norm over all shards
                    elif tp > 1:
                        clip_grad_norm_dtensor(list(model.parameters()), a.clip)
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_s.append(time.perf_counter() - t0)
        if comm is not None:
            meas["collectives"] = comm.summary()
        if measuring:
            meas["params"] = measure.param_bytes(model)
            meas["grads"] = measure.grad_bytes(model)
            meas["optimizer_states"] = (opt.state_bytes() if isinstance(opt, Zero1Optimizer)
                                        else measure.optimizer_state_bytes(opt))
            if device.type == "cuda":
                meas["cuda_peak_allocated"] = torch.cuda.max_memory_allocated(device)
        g = loss.detach().float()
        full = getattr(g, "full_tensor", None)  # DTensor loss under loss_parallel
        g = (full() if callable(full) else g).clone()
        if world > 1:
            dist.all_reduce(g)
            g /= world
        losses.append(g.item())

    gathered: list[dict[str, Any]] = [meas]
    if world > 1:
        gathered = [None] * world  # type: ignore[list-item]
        dist.all_gather_object(gathered, meas)
    if rank == 0:
        name = run_name(a, world)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        record = {
            "name": name,
            "args": vars(a),
            "world_size": world,
            "data_world": data_world,
            "tp": tp,
            "backend": a.backend,
            "device": device.type,
            "torch": torch.__version__,
            "host": {"platform": platform.platform(), "machine": platform.machine(),
                     "cpus": os.cpu_count()},
            "model": cfg.__dict__ | {"n_params": n_params},
            "ranks": gathered,
            "losses": losses,
            "step_seconds": step_s,
        }
        (out / f"{name}.json").write_text(json.dumps(record, indent=1))
        print(f"[{name}] params={n_params:,} loss {losses[0]:.4f} -> {losses[-1]:.4f} "
              f"| rank0 params={gathered[0]['params']:,}B grads={gathered[0]['grads']:,}B "
              f"optim={gathered[0]['optimizer_states']:,}B acts={gathered[0]['activations']:,}B "
              f"unsharded@fwd={gathered[0]['unsharded_params_after_forward']:,}B")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
