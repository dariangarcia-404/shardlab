# shardlab

How much memory does each GPU need to train a transformer with DDP, ZeRO-1/2/3 or
FSDP, how many bytes cross the interconnect per step, and roughly how long does a step
take? `shardlab` answers that with an explicit analytical model, recommends a strategy,
and checks the model against real multi-process training runs by measuring the tensors
each rank actually holds.

* **`shardlab.model`**: per-GPU memory (parameters, gradients, optimizer states,
  activations, FSDP's gathered buffers, fragmentation), per-step collective volume and a
  step-time estimate, for DDP, ZeRO-1, FSDP `SHARD_GRAD_OP` / `FULL_SHARD` /
  `HYBRID_SHARD`, tensor + sequence parallelism, activation checkpointing, bf16/fp16
  mixed precision, AdamW / 8-bit Adam. Every formula and assumption is in
  [`docs/formulas.md`](docs/formulas.md), with citations.
* **`shardlab plan`**: ranks strategies and recommends the fastest one that fits.
* **`shardlab.validation`**: `torchrun` scripts that train a small GPT under each strategy
  (DDP, ZeRO-1, FSDP1 `FullyShardedDataParallel` and FSDP2 `fully_shard`; gloo on CPU
  here, the same scripts run on NCCL), measure per-rank tensor bytes, compare them with
  the model, and check that every strategy produces the same loss curve as single-process
  training.
* **`shardlab.zero`**: ZeRO-1 written from scratch on `torch.distributed` collectives
  (one short, commented file), tested for equivalence with single-process training.

![What each ZeRO stage keeps on each GPU](docs/zero_stages.svg)

*Bytes per parameter on each of 4 GPUs for mixed-precision AdamW (2 + 2 + 12 bytes per
parameter). Faint boxes are held by other ranks. N = number of data-parallel ranks.*

## Quick start

```bash
pip install -e ".[dev]"          # torch, tabulate; dev adds pytest, ruff, mypy, matplotlib

shardlab plan --model llama-7b --gpus 8 --gpu h100-80g
shardlab explain --model llama-7b --gpus 8 --gpu rtx4090-24g --strategy zero3 --ckpt
shardlab models; shardlab gpus   # presets

pytest                           # ~1 min on CPU, includes 2-4 process gloo tests
python -m shardlab.validation.suite      # the full CPU validation matrix (~10 min)
python -m shardlab.validation.report     # -> results/cpu-gloo/validation.md
```

`python -m shardlab ...` works without installing. A single run looks like:

```bash
torchrun --nproc-per-node 4 -m shardlab.validation.train --strategy fsdp_full
torchrun --nproc-per-node 8 -m shardlab.validation.train --strategy fsdp_full --backend nccl
```

Strategies: `single`, `ddp`, `zero1` (this repo's implementation), `fsdp_no_shard`,
`fsdp_grad_op`, `fsdp_full`, `fsdp_hybrid` (FSDP1) and `fsdp2_grad_op`, `fsdp2_full`,
`fsdp2_hybrid` (FSDP2); `--ckpt`, `--attn sdpa`, `--precision bf16`, `--arch llama` and the
model dimensions are flags. On macOS, gloo is pinned to the loopback interface
(`GLOO_SOCKET_IFNAME=lo0`); without it, rendezvous can hang resolving the hostname.

```text
$ shardlab plan --model llama-7b --gpus 8 --gpu h100-80g --top 5
llama-7b: 6.74B params | 8x h100-80g (80 GiB, 1 node(s) of 8) | bf16-mixed, adamw, seq 2048, ...
| strategy    | params | grads | optim | acts | temp | total GiB | fits | comm GB/step | step s (lo-hi) | tok/s/GPU |
|-------------|--------|-------|-------|------|------|-----------|------|--------------|----------------|-----------|
| zero1       | 12.6   | 12.6  | 9.4   | 10.0 | 0.0  | 46.5      | yes  | 23.6         | 0.178-0.243    | 11,537    |
| zero2       | 3.1    | 3.1   | 6.3   | 10.0 | 12.9 | 38.8      | yes  | 23.6         | 0.178-0.243    | 11,537    |
| zero3       | 3.1    | 3.1   | 6.3   | 10.0 | 1.6  | 26.4      | yes  | 35.4         | 0.178-0.276    | 11,537    |
| ddp+tp2sp   | 6.3    | 6.3   | 37.7  | 5.0  | 0.0  | 56.7      | yes  | 12.3         | 0.0947-0.123   | 10,810    |
| zero1+tp2sp | 6.3    | 6.3   | 9.4   | 5.0  | 0.0  | 28.5      | yes  | 12.3         | 0.0947-0.123   | 10,810    |
| ddp         | 12.6   | 12.6  | 75.3  | 10.0 | 0.0  | 112.4     | no   | 23.6         | 0.178-0.243    | 11,537    |

Recommended: zero1  ->  ZeRO-1 (ZeroRedundancyOptimizer)
  46.5 of 80 GiB per GPU, est. 0.178-0.243 s/step, 11,537 tokens/s/GPU
Assumptions: 50% of peak FLOP/s, 80% of link bandwidth, 10% fragmentation on dynamic memory, 1 GiB runtime reserve.
```

"Fastest" means the highest estimated tokens/s per GPU, assuming data-parallel
communication overlaps with compute. Ties (here: ZeRO-1/2/3, whose communication all
hides behind compute on NVLink) go to the least sharding. The step-time range is
"perfect overlap" to "no overlap". Memory is the number to trust; step time is a
first-order estimate whose efficiency knobs you should calibrate (`--compute-efficiency`,
`--link-efficiency`).

## Validation: measured on this machine

46 `torchrun` jobs on one Apple-silicon Mac (18 CPU cores, torch 2.15, gloo backend, at
most 8 processes): a GPT-2-style model (4 layers, h=256, vocab 512, seq 128, 3.3M
parameters, 4 sequences per rank), a Llama-style variant (RMSNorm, SwiGLU, RoPE, GQA with
2 KV heads), and a 29.5M-parameter configuration, under DDP, this repo's ZeRO-1, FSDP1
(`NO_SHARD`, `SHARD_GRAD_OP`, `FULL_SHARD`, `HYBRID_SHARD`) and FSDP2 (`fully_shard`,
including HSDP), with and without activation checkpointing, SDPA attention and bf16
mixed precision. Everything is fp32 unless marked.

**How bytes are measured.** Not RSS. After a step, each rank sums the unique storages of
its parameters (FSDP1 FlatParameter shards, FSDP2 DTensor local shards), `.grad`
tensors and optimizer state. During forward, `torch.autograd.graph.saved_tensors_hooks`
records every tensor autograd saves for backward (activations; parameters excluded).
Right after forward, FSDP's all-gathered parameter buffers are inspected to see what is
still unsharded. Each number is compared with `shardlab.model` for the same config.

**Result: 210 measured quantities in 42 runs; the largest prediction error is 0.082%.**
Parameters, gradients and gathered buffers match to the byte. Activations match to the
byte except for the 4-byte scalar that `nll_loss` saves. The non-zero errors are both
explained: optimizer state is off by up to 0.003% because PyTorch keeps a 4-byte `step`
counter per parameter tensor, and the three bf16 runs are 0.082% under on activations
because CPU LayerNorm stores its mean/rstd in bf16 where the model assumes CUDA's fp32
(exactly 18,432 bytes). Selected rows, in MiB per rank (full table:
[`results/cpu-gloo/validation.md`](results/cpu-gloo/validation.md)):

| run (GPT-2-style, 3.3M params) | ranks | params | grads | optimizer | activations | gathered after fwd | worst error |
|---|---|---|---|---|---|---|---|
| DDP | 4 | 12.678 | 12.678 | 25.356 | 42.043 | 0 | 0.001% |
| ZeRO-1 (`shardlab.zero`) | 4 | 12.678 | 12.678 | 6.339 | 42.043 | 0 | 0.000% |
| FSDP `SHARD_GRAD_OP` | 4 | 3.169 | 3.169 | 6.339 | 42.043 | 12.678 | 0.000% |
| FSDP `FULL_SHARD` | 4 | 3.169 | 3.169 | 6.339 | 42.043 | 0.627 | 0.000% |
| FSDP `FULL_SHARD` | 8 | 1.585 | 1.585 | 3.169 | 42.043 | 0.627 | 0.001% |
| FSDP `FULL_SHARD` + checkpointing | 4 | 3.169 | 3.169 | 6.339 | 4.012 | 0.627 | 0.000% |
| FSDP `FULL_SHARD` + SDPA attention | 4 | 3.169 | 3.169 | 6.339 | 34.105 | 0.627 | 0.000% |
| FSDP `FULL_SHARD`, bf16 mixed precision | 4 | 3.169 | 3.169 | 6.339 | 21.525 | 0.313 | 0.082% |
| FSDP `HYBRID_SHARD` (2 × 2) | 4 | 6.339 | 6.339 | 12.678 | 42.043 | 0.627 | 0.000% |
| FSDP2 `fully_shard` | 4 | 3.169 | 3.169 | 6.339 | 42.043 | 0.627 | 0.003% |
| FSDP `FULL_SHARD`, 29.5M-param config | 4 | 28.177 | 28.177 | 56.354 | 178.074 | 16.504 | 0.000% |
| Llama-style, FSDP `FULL_SHARD` | 4 | 2.940 | 2.940 | 5.879 | 48.025 | 1.001 | 0.000% |

What the measurements show, beyond "the formulas are right":

* **`SHARD_GRAD_OP` holds the entire unsharded model from forward to the end of
  backward** (12.678 MiB on every rank, the same as DDP, on top of the 3.169 MiB shard),
  so its peak parameter memory is not lower than DDP's; the savings are the gradients
  and optimizer state.
* **`FULL_SHARD` does not free everything after forward**: the root unit (embeddings,
  final norm; 0.627 MiB here, 0.5 GB for Llama-7B in bf16) stays gathered because backward
  needs it first. FSDP2 behaves the same with its default `reshard_after_forward=None`;
  passing `True` to the root reshards it, which an early version of this harness did by
  accident until the measurement disagreed with the model.
* **bf16 mixed precision** keeps the fp32 shards (3.169 MiB) and gathers bf16 copies
  (0.313 MiB, half of fp32), and halves activations, as modelled.
* **Checkpointing** cuts activations from 42.0 to 4.0 MiB (layer inputs plus the fp32
  log-softmax); **SDPA** removes exactly the a·s²·b attention-probability term (8 MiB)
  and adds its 64 KiB log-sum-exp.

**Numerical equivalence.** Every distributed run is compared with single-process training
on the same global batch for 50 steps (10 for the 29.5M config). At 4 and 8 ranks the
largest loss difference in any run is 5.7e-6 (GPT-2-style) and 1.6e-5 (Llama-style). At 2
ranks it reaches 1.1e-4, at a loss spike in step 6 that every configuration goes through.
To tell real bugs from rounding, the report includes a *noise floor*: the
single-process run itself with 2-way gradient accumulation, which is mathematically
identical but sums in a different order. At 2 ranks that run deviates by 8.0e-5, so
the distributed runs are 0.9 to 1.4 times the noise floor. All 34 comparisons pass the
stated criterion (max deviation ≤ 1e-4, or ≤ 2× the noise floor of the same
configuration). The loss falls from about 6.3 to 3.0 / 2.4 / 2.0 (global batch of 8 / 16
/ 32 sequences) over the 50 steps, so these are real training curves, not a model sitting
at initialization.

![Loss curves](results/cpu-gloo/loss_curves.png)

Reproduce: `python -m shardlab.validation.suite && python -m shardlab.validation.report`
(about 10 minutes here). Every run's raw JSON is in [`results/raw/`](results/raw).

## Worked example: Llama-7B with AdamW on 8 × 24 GB

Setup: Llama-7B (6.74B parameters), bf16 mixed precision, AdamW, sequence length 2048,
micro-batch 1, flash attention, 8 GPUs with 24 GiB each in one PCIe node.

**DDP needs 112 GiB per GPU.** Every rank holds the whole training state: 2 bytes of bf16
weights, 2 bytes of bf16 gradients, 4 bytes of fp32 master weights and 8 bytes of Adam
moments per parameter, so 16 × 6.74B = 108 GB (100.4 GiB) before any activation is stored.
This is the ZeRO paper's 16Ψ, more than four times the card.

**ZeRO-1 and ZeRO-2 aren't enough either.** Sharding the optimizer (ZeRO-1) leaves the
replicated bf16 weights and gradients: 4Ψ + 12Ψ/8 = 34.5 GiB. Sharding gradients too
(FSDP `SHARD_GRAD_OP`) brings the persistent state down to 16Ψ/8 = 12.6 GiB, but the
whole bf16 model is all-gathered for forward and kept until backward ends, 2Ψ = 12.6 GiB
more. That is 25 GiB of states before activations.

**FULL_SHARD fixes the states, but activations still don't fit.** With parameters sharded
too, the states are 16Ψ/8 = 12.6 GiB, and only the root unit (embeddings + LM head, which
FSDP does not reshard after forward) plus two layers are gathered at a time (1.2 GiB).
Without checkpointing each of the 32 layers keeps ~18.75·s·b·h bf16 values for backward
(SwiGLU's four `s·f`-sized tensors dominate): 9.7 GiB of activations, for 26.4 GiB in
total.

**FULL_SHARD + activation checkpointing fits: 16.9 GiB.** Checkpointing keeps only each
layer's input (32 × 2048 × 4096 × 2 bytes = 0.5 GiB) plus the fp32 log-softmax over the
32,000-token vocabulary (0.24 GiB), and rebuilds one layer at a time during backward
(0.3 GiB). The cost is one extra forward pass, about 33% more compute.

```text
$ shardlab plan --model llama-7b --gpus 8 --gpu rtx4090-24g --max-tp 1 --all
| strategy   | params | grads | optim | acts | temp | total GiB | fits | comm GB/step | step s (lo-hi) | tok/s/GPU |
|------------|--------|-------|-------|------|------|-----------|------|--------------|----------------|-----------|
| zero3+ckpt | 3.1    | 3.1   | 6.3   | 1.4  | 1.6  | 16.9      | yes  | 35.4         | 1.41-2.79      | 1,450     |
| ddp        | 12.6   | 12.6  | 75.3  | 10.0 | 0.0  | 112.4     | no   | 23.6         | 1.06-1.99      | 1,925     |
| zero1      | 12.6   | 12.6  | 9.4   | 10.0 | 0.0  | 46.5      | no   | 23.6         | 1.06-1.99      | 1,925     |
| zero2      | 3.1    | 3.1   | 6.3   | 10.0 | 12.9 | 38.8      | no   | 23.6         | 1.06-1.99      | 1,925     |
| zero3      | 3.1    | 3.1   | 6.3   | 10.0 | 1.6  | 26.4      | no   | 35.4         | 1.38-2.45      | 1,482     |
| ddp+ckpt   | 12.6   | 12.6  | 75.3  | 1.4  | 0.0  | 103.0     | no   | 23.6         | 1.41-2.33      | 1,450     |
| zero1+ckpt | 12.6   | 12.6  | 9.4   | 1.4  | 0.0  | 37.1      | no   | 23.6         | 1.41-2.33      | 1,450     |
| zero2+ckpt | 3.1    | 3.1   | 6.3   | 1.4  | 12.9 | 29.4      | no   | 23.6         | 1.41-2.33      | 1,450     |

Recommended: zero3+ckpt  ->  FSDP FULL_SHARD, activation checkpointing
```

(`optim` includes the fp32 master weights; `acts` includes transient logits and the
recompute buffer; `temp` is FSDP's gathered parameters and unsharded gradients;
`total` adds a 10% fragmentation allowance and 1 GiB for the CUDA context and NCCL.)

Two things the table also shows. ZeRO-3 moves 1.5× the bytes of DDP (35.4 vs 23.6 GB per
GPU per step), which over PCIe is about as long as the compute, so the step time could be
anywhere from 1.4 to 2.8 s depending on overlap. And if you allow tensor parallelism (drop
`--max-tp 1`), the planner prefers FULL_SHARD + TP=2 by about 4% (no checkpointing
needed, activations are halved instead); that margin is well inside the uncertainty of
the efficiency assumptions, and TP over PCIe without peer-to-peer is exactly where those
assumptions are weakest.

## ZeRO-1 from scratch

[`shardlab/zero/zero1.py`](shardlab/zero/zero1.py) is the whole algorithm on plain
collectives (condensed):

```python
grad_shard = torch.empty_like(self.shard)
dist.reduce_scatter_tensor(grad_shard, self.flat_grad)     # rank r gets sum of shard r
grad_shard.div_(self.world)
if self.max_grad_norm is not None:                         # global norm needs one all-reduce
    sq = grad_shard.float().pow(2).sum(); dist.all_reduce(sq)
    grad_shard.mul_(torch.clamp(self.max_grad_norm / (sq.sqrt() + 1e-6), max=1.0))
self.shard.grad = grad_shard
self.optimizer.step()                                       # AdamW on 1/N of the elements
dist.all_gather_into_tensor(self.flat_param, self.shard.detach().clone())
```

At construction all parameters and gradients are re-homed into one flat, padded buffer
(`p.data` and `p.grad` become views), so a rank's shard is a contiguous view that the
optimizer updates in place, as DeepSpeed and FSDP do. Communication is reduce-scatter +
all-gather, the same 2Ψ(N−1)/N bytes as DDP's all-reduce. The tests check that 2 and 3
ranks (the latter exercising padding) reproduce single-process training with and without
gradient clipping, for SGD (to 1e-6) and AdamW (to 1e-4: Adam divides by √v, which
magnifies ulp-level differences in near-zero gradients), that a 1-rank run is bit-identical to
`torch.optim.AdamW`, and that optimizer state is exactly 1/N of the AdamW state.

ZeRO-1 is exact only for elementwise optimizers. LAMB's per-tensor trust ratio, Shampoo
or Adafactor's factored moments couple elements across a tensor and would need extra
communication.

## Caveats

* **CPU/gloo validates memory accounting and numerical correctness, not GPU performance.**
  The tensors each rank allocates, what FSDP gathers and frees, and what autograd saves
  are the same on CPU and CUDA up to a few kernel-level differences (next bullets), so the
  memory model and the equivalence checks carry over.
  Throughput, overlap, NCCL bandwidth and the CUDA caching allocator do not; the step-time
  model is unvalidated, and the CPU step times in the report mean nothing for GPUs.
* **No GPU numbers are claimed.** [`docs/gpu-recipe.md`](docs/gpu-recipe.md) is the recipe
  for a rented multi-GPU box (same scripts, `--backend nccl`, which also records
  `torch.cuda.max_memory_allocated`), and
  [`docs/results-template.md`](docs/results-template.md) is the format for reporting them.
* **The validated quantities are tensor bytes, not peak memory.** Peak on a GPU adds
  allocator fragmentation, the CUDA context, NCCL buffers and the timing of frees; the
  model covers those with explicit allowances that you should tune per stack.
* **Activation formulas assume the kernels in [`shardlab/nn/gpt.py`](shardlab/nn/gpt.py).**
  Those match Megatron-style accounting (fused-style RMSNorm, separate Q/K/V for Llama,
  fp32 cross-entropy). Other implementations save different tensors: composite
  `F.rms_norm` saves one more `s·b·h` per norm, a fused QKV view can pin the whole QKV
  output, CPU dropout keeps a full-width mask. These show up as clearly attributable
  differences, which is why the activation model is term-by-term.
* **Not modelled:** pipeline parallelism, CPU/NVMe offload, MoE/expert parallelism,
  optimizer-step scratch buffers, latency of small collectives. Tensor parallelism is
  modelled but not empirically validated here (no TP implementation in the harness).
* **The validation models are small** (3–30M parameters) so the matrix runs in minutes on
  a laptop. Exactness does not depend on scale; the one scale-dependent term the model
  drops is FSDP's padding to a multiple of N (at most N−1 elements per FlatParameter in
  FSDP1, N−1 rows per parameter in FSDP2).
* Mixed-precision runs on CPU use bf16, whose GEMMs are ~300× slower than fp32 on the
  reference machine, so those runs are only long enough to measure memory.

## Layout

```text
shardlab/model/        analytical model: params, policy, activations, memory, comm, perf, planner
shardlab/cli.py        `shardlab plan | explain | models | gpus`
shardlab/nn/gpt.py     reference GPT-2/Llama-style model built from the same config
shardlab/zero/zero1.py ZeRO-1 on raw collectives
shardlab/validation/   train.py (torchrun), measure.py, suite.py, report.py
docs/                  formulas.md, gpu-recipe.md, results-template.md, zero_stages.svg
scripts/make_diagram.py  regenerates docs/zero_stages.svg
results/cpu-gloo/      validation report, loss curves; results/raw/ has every run's JSON
tests/                 pytest suite (unit + multi-process gloo)
```

## License

Apache-2.0. Copyright 2026 Darian Garcia.
