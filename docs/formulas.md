# Formulas and assumptions

Everything `shardlab.model` computes is written out here, with where it comes
from. Notation:

| symbol | meaning |
|---|---|
| Ψ | parameters held by one tensor-parallel rank (`count_params(cfg, tp).total`) |
| N | ranks the model states are sharded over (DP degree; node-local DP degree for HYBRID_SHARD) |
| L, h, a, a_kv, f, V | layers, hidden size, attention heads, KV heads, MLP inner size, vocabulary |
| s, b | sequence length, micro-batch size per GPU |
| t | tensor-parallel degree |
| p, g, m, o | bytes per element of: compute weights, gradients, fp32 master weights, optimizer state |

## 1. Parameters

Counted from the architecture, not looked up; `tests/test_params.py` checks the
presets against their published sizes (GPT-2 124M/355M/774M/1.56B, Llama-7B
6,738,415,616, Llama-2-70B 68,976,648,192, Llama-3-8B 8,030,261,248) and
checks the formula against `sum(p.numel())` of the PyTorch module.

* GPT-2 block: `12h² + 13h` (fused QKV with bias, output projection, 4h MLP, two LayerNorms).
* Llama block: `h·(a + 2a_kv)·d + h² + 3hf + 2h` (no biases, SwiGLU, two RMSNorms).

Under tensor parallelism (Megatron-LM, [Shoeybi et al. 2019]) every GEMM weight
and the embedding/output projection are divided by `t`; norm weights and
row-parallel biases are replicated.

## 2. Model states (params, grads, optimizer)

From ZeRO ([Rajbhandari et al. 2020], Sec. 3.1 and 5): mixed-precision Adam
needs `2Ψ + 2Ψ + KΨ` bytes with `K = 12` (fp32 master weights, momentum,
variance), i.e. 16Ψ per GPU under plain data parallelism. Precision policies:

| policy | p | g | m | activations |
|---|---|---|---|---|
| `fp32` | 4 | 4 | 0 | 4 |
| `bf16-mixed`, `fp16-mixed` | 2 | 2 | 4 | 2 |

Optimizers: AdamW `o = 8`; 8-bit blockwise Adam ([Dettmers et al. 2022])
`o = 2 + 2·4/2048` (two uint8 states plus one fp32 absmax per 2048-element
block per state); SGD with momentum `o = 4`.

Per-GPU bytes by strategy (sharded over N):

| strategy | PyTorch | params | grads | master | optimizer | transient |
|---|---|---|---|---|---|---|
| `ddp` | DDP / FSDP `NO_SHARD` | pΨ | gΨ | mΨ | oΨ | – |
| `zero1` | `ZeroRedundancyOptimizer`, `shardlab.zero` | pΨ | gΨ | mΨ/N | oΨ/N | – |
| `zero2` | FSDP `SHARD_GRAD_OP` | sΨ/N | sΨ/N | (in params) | oΨ/N | pΨ unsharded params for all of fwd+bwd; one unit's grads |
| `zero3` | FSDP `FULL_SHARD` | sΨ/N | sΨ/N | (in params) | oΨ/N | root unit + 2 layer units of unsharded params; one unit's grads |
| `hybrid` | FSDP `HYBRID_SHARD` | as `zero3` with N = DP ranks per node | | | | |

`s = m if m > 0 else p` is the storage dtype of FSDP's sharded
`FlatParameter`. FSDP keeps the sharded parameter in fp32 and all-gathers a
bf16 copy, so the sharded parameter *is* the master copy, and its gradient is
kept in fp32. That gives the ZeRO paper's `16Ψ/N` for stage 3 exactly; for
stage 2 FSDP holds `2Ψ + 16Ψ/N` at peak where the paper's DeepSpeed accounting
gives `2Ψ + 14Ψ/N` (fp16 gradient partitions). `tests/test_memory.py`
reproduces the paper's Figure 1 example (Ψ = 7.5B, N = 64: 120 / 31.4 / 16.6 /
1.9 GB).

Two FSDP details the model includes because the validation runs showed them:

* The **root** FSDP unit (embeddings, final norm, LM head when everything
  else is wrapped per block) is *not* resharded after forward under
  `FULL_SHARD`, because backward needs it first. On Llama-7B that is 262M
  parameters (0.5 GB in bf16) that stay gathered through the step. FSDP2
  (`fully_shard`) does the same with its default `reshard_after_forward=None`;
  passing `True` explicitly to the root reshards it, trading those bytes for
  one more all-gather at the start of backward. The validation measures this
  buffer directly after forward.
* FSDP pads each FlatParameter to a multiple of N. The model ignores padding;
  it is the main source of the (tiny) measured-vs-predicted error.

DDP is modelled with `gradient_as_bucket_view=True`; with the default (`False`)
the all-reduce buckets are a second full copy of the gradients (+gΨ).

## 3. Activations

Term by term following [Korthikanti et al. 2022], Sec. 4, which gives
`sbh·(34 + 5as/h)` bytes per layer for 16-bit activations with dropout. The
code keeps every tensor that autograd saves as a separate term so it also
covers fp32, SwiGLU, GQA, flash attention and checkpointing. Per layer, in
elements:

| saved tensor | elements | TP split |
|---|---|---|
| norm1 input, QKV input (norm1 output) | 2·sbh | replicated (÷t with sequence parallel) |
| Q, K, V | eager: 3·sbh (GQA heads materialised); flash: (1 + 2a_kv/a)·sbh | ÷t |
| softmax output (eager only) | a·s²·b | ÷t |
| attention log-sum-exp (flash only) | a·s·b (fp32) | ÷t |
| output-projection input | sbh | ÷t |
| norm2 input, MLP input | 2·sbh | replicated (÷t with SP) |
| GELU MLP: GELU input + fc2 input | 2·sbf | ÷t |
| SwiGLU MLP: gate, silu(gate), up, down-proj input | 4·sbf | ÷t |
| norm statistics (fp32) | LayerNorm 2, RMSNorm 1 per token per norm | replicated (÷t with SP) |
| dropout (optional) | 2·sbh residual masks, a·s²·b mask + a·s²·b output (eager) | |

With `f = 4h`, 2-byte activations, 1-byte masks and no TP this sums to the
paper's `34sbh + 5as²b` plus the norm statistics the paper leaves out;
`tests/test_memory.py` checks the TP (`10 + 24/t + 5as/(ht)`) and
sequence-parallel (`(34 + 5as/h)/t`) forms too.

Outside the blocks: token ids and targets (int64), final norm input and
statistics, LM-head input, and the fp32 log-softmax output saved by
cross-entropy (`4·sbV`, split by `t` for a vocab-parallel loss). The forward
logits and backward logit gradient are counted as a transient
`sbV·(act + 4)`.

**Activation checkpointing** (full, per block, [Chen et al. 2016]): only each
block's input is kept (`L·sbh`), and during backward one block's activations
are rebuilt at a time (one per-layer term, transient). Compute grows by one
extra forward of the blocks (≈ +33%).

**Measured, not assumed.** `tests/test_activations_measured.py` runs the
reference model in `shardlab.nn` under `torch.autograd.graph.saved_tensors_hooks`
and asserts that the bytes of the unique storages autograd saves equal the
formula *exactly*, for GPT-2/Llama, MHA/GQA, eager/SDPA, checkpointing and
dropout, in fp32 and bf16. Two CPU-vs-CUDA kernel differences are parameters
rather than hidden: CPU dropout stores its mask in the activation dtype (CUDA:
1-byte bool), and the CPU LayerNorm keeps its statistics in bf16 for bf16 input
(CUDA: fp32).

Reaching the textbook numbers required implementation choices that production
stacks also make: an RMSNorm whose autograd function saves only `x` and
`1/rms` (the composite `F.rms_norm` also saves the normalised output, +sbh per
norm), and separate Q/K/V projections for Llama (with a fused QKV GEMM, the V
view pins the whole QKV output).

## 4. Communication per optimizer step

Ring collectives, bandwidth term only (see the NCCL tests' performance notes):
for a payload of S bytes over n ranks each rank sends `S(n−1)/n` for
all-gather or reduce-scatter and `2S(n−1)/n` for all-reduce. With G gradient
accumulation micro-steps:

| strategy | collectives per optimizer step |
|---|---|
| `ddp` | all-reduce(gΨ) once (`no_sync` while accumulating) |
| `zero1` | reduce-scatter(gΨ) + all-gather(pΨ) once |
| `zero2` | G × [all-gather(pΨ) in forward + reduce-scatter(gΨ)] |
| `zero3` | G × [all-gather(pΨ) forward + all-gather(pΨ) backward + reduce-scatter(gΨ)] |
| `hybrid` | `zero3` inside a node + G × all-reduce(gΨ/N) across nodes |
| TP | 4 all-reduces of the `s·b·h` activation per layer per micro-step (6 with checkpointing); with SP, all-gather + reduce-scatter of the same volume |

So DDP, ZeRO-1 and ZeRO-2 move 2Ψ per step and ZeRO-3 3Ψ, as in ZeRO Sec. 7.
DP collectives use NVLink bandwidth while the group fits in one node and NIC
bandwidth once it spans nodes; TP groups are always intra-node.

## 5. Step time

* FLOPs per micro-step: `6·P_gemm·sb + 12·L·s²·b·h + 6·V·h·sb`, i.e. the 6ND
  rule ([Kaplan et al. 2020]) over GEMM weights plus attention's two batched
  matmuls ([Narayanan et al. 2021]), non-causal. Checkpointing adds one forward
  of the blocks. Divided by `t`, multiplied by G.
* `compute = FLOPs / (peak · compute_efficiency)`, peak from the GPU preset's
  dense bf16 (or fp32) spec-sheet number.
* `comm = Σ bytes_sent / (link_bandwidth · link_efficiency)`.
* Reported range: `compute + TP + max(0, DP − compute)` (DP fully overlapped
  with compute) to `compute + TP + DP` (no overlap).

The planner ranks fitting strategies by estimated tokens/s per GPU at the
optimistic end and breaks ties (3 significant digits) toward less sharding,
no TP, no checkpointing.

## 6. Assumptions you should change for your hardware

| knob | default | why |
|---|---|---|
| `compute_efficiency` | 0.5 | 40–55% MFU is typical for well-tuned dense LLM training; small models and PCIe boxes do worse |
| `link_efficiency` | 0.8 | NCCL bus bandwidth vs. nominal link rate |
| `fragmentation` | 10% of activations + transients | caching-allocator fragmentation; `expandable_segments` lowers it |
| `runtime_reserve_gib` | 1.0 | CUDA context, NCCL and cuBLAS workspaces |
| `inflight_units` | 2 | FSDP prefetch: current + next unit gathered |
| GPU presets | spec sheets | dense (non-sparse) peak; NIC bandwidth per GPU is a cluster property, override with `--inter-node-GBps` |

Not modelled: pipeline parallelism, CPU/NVMe offload, expert parallelism,
optimizer-step temporaries (`foreach` AdamW allocates scratch the size of the
local shard, after activations are freed), allocator rounding, and
communication latency (α) terms, which matter for small messages.

## References

* [Rajbhandari et al. 2020] S. Rajbhandari, J. Rasley, O. Ruwase, Y. He. *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models.* SC 2020. arXiv:1910.02054
* [Korthikanti et al. 2022] V. Korthikanti et al. *Reducing Activation Recomputation in Large Transformer Models.* MLSys 2023. arXiv:2205.05198
* [Shoeybi et al. 2019] M. Shoeybi et al. *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism.* arXiv:1909.08053
* [Narayanan et al. 2021] D. Narayanan et al. *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM.* SC 2021. arXiv:2104.04473
* [Zhao et al. 2023] Y. Zhao et al. *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel.* VLDB 2023. arXiv:2304.11277
* [Wang et al. 2023] G. Wang et al. *ZeRO++: Extremely Efficient Collective Communication for Giant Model Training* (hierarchical partitioning). arXiv:2306.10209
* [Dettmers et al. 2022] T. Dettmers et al. *8-bit Optimizers via Block-wise Quantization.* ICLR 2022. arXiv:2110.02861
* [Chen et al. 2016] T. Chen et al. *Training Deep Nets with Sublinear Memory Cost.* arXiv:1604.06174
* [Dao et al. 2022] T. Dao et al. *FlashAttention.* NeurIPS 2022. arXiv:2205.14135
* [Kaplan et al. 2020] J. Kaplan et al. *Scaling Laws for Neural Language Models.* arXiv:2001.08361
* NVIDIA nccl-tests, *Performance reported by NCCL tests* (algorithm vs. bus bandwidth), `doc/PERFORMANCE.md`.
