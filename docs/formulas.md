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
| norm1 input | sbh | replicated (÷t with sequence parallel) |
| QKV input (norm1 output) | sbh | replicated; with SP see below |
| Q, K, V | eager: 3·sbh (GQA heads materialised); flash: (1 + 2a_kv/a)·sbh | ÷t |
| softmax output (eager only) | a·s²·b | ÷t |
| attention log-sum-exp (flash only) | a·s·b (fp32) | ÷t |
| output-projection input | sbh | ÷t |
| norm2 input | sbh | replicated (÷t with SP) |
| MLP input (norm2 output) | sbh | replicated; with SP see below |
| GELU MLP: GELU input + fc2 input | 2·sbf | ÷t |
| SwiGLU MLP: gate, silu(gate), up, down-proj input | 4·sbf | ÷t |
| norm statistics (fp32) | LayerNorm 2, RMSNorm 1 per token per norm | replicated (÷t with SP) |
| dropout (optional) | 2·sbh residual masks, a·s²·b mask + a·s²·b output (eager) | |

With `f = 4h`, 2-byte activations, 1-byte masks and no TP this sums to the
paper's `34sbh + 5as²b` plus the norm statistics the paper leaves out;
`tests/test_memory.py` checks the TP (`10 + 24/t + 5as/(ht)`) and
sequence-parallel (`(34 + 5as/h)/t`) forms too.

**Sequence parallelism: which GEMM input is saved.** Under SP the input of each
column-parallel GEMM (QKV, MLP-in, LM head) is all-gathered from sequence shards
first. Megatron-LM, and therefore Korthikanti et al.'s `(34 + 5as/h)/t`, saves the
local shard and all-gathers it a second time in backward for the weight gradient.
PyTorch's `parallelize_module` (DTensor) saves the gathered tensor, so those three
terms are full-size: `2·sbh(1 − 1/t)` more per layer and `sbh(1 − 1/t)` more for
the LM head, in exchange for no backward all-gather. The model follows PyTorch by
default (validated on gloo, Section 7); `Strategy(sp_regather=True)` selects
Megatron-LM's variant (paper form, not measured here). For Llama-7B with TP=2 + SP
the difference is 5.0 vs 5.5 GiB of activations per GPU.

Outside the blocks: token ids and targets (int64), final norm input and
statistics, LM-head input, and the fp32 log-softmax output saved by
cross-entropy (`4·sbV`, split by `t` for a vocab-parallel loss; PyTorch's
`loss_parallel` saves nothing else that scales with V). The forward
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
| `zero3` | G × [all-gather(pΨ) forward + all-gather(p(Ψ − Ψ_root)) backward + reduce-scatter(gΨ)] |
| `hybrid` | `zero3` inside a node + G × all-reduce(gΨ/N) across nodes |
| TP | see below |

So DDP, ZeRO-1 and ZeRO-2 move 2Ψ per step and ZeRO-3 3Ψ, as in ZeRO Sec. 7,
minus the root unit (embeddings, final norm, LM head), which FSDP keeps gathered
from forward into backward and so gathers only once (measured for FSDP1 and FSDP2;
Llama-7B: 34.9 instead of 35.4 GB per GPU per step on 8 GPUs).

**Tensor parallelism**, per micro-step, within the TP group of t ranks, with
`A = s·b·h` activation bytes:

| where | without SP | with SP |
|---|---|---|
| each layer, forward | 2 all-reduce(A) (after the row-parallel attention output and MLP-out GEMMs) | 2 all-gather(A) + 2 reduce-scatter(A) |
| each layer, backward | 2 all-reduce(A) (input gradients of the column-parallel GEMMs) | 2 all-gather(A) + 2 reduce-scatter(A) |
| each layer, checkpointing | + the forward collectives again | + the forward collectives again |
| vocab-parallel embedding | all-reduce(A) forward | reduce-scatter(A) forward, all-gather(A) backward; with learned absolute positions (GPT-2) all-reduce(A), add positions, split (as Megatron-LM does) |
| LM head (column-parallel) | all-reduce(A) of its input gradient | all-gather(A) forward, reduce-scatter(A) backward |
| vocab-parallel cross-entropy | 3 all-reduce(s·b fp32): max, Σexp, target logit | same |
| norm weights | none (replicated input, identical gradients) | 1 all-reduce per weight/bias gradient (partial sums over sequence shards) |
| `sp_regather` (Megatron-LM) | – | + 2 all-gather(A) per layer + 1 for the LM head, in backward |

A ring all-gather plus reduce-scatter sends what one all-reduce does, so SP moves
the same activation bytes as plain TP. The original model had only the
`4L` per-layer all-reduces; the embedding/LM-head terms add `2·A` per micro-step
(small at Llama scale, `2/(4L)`, but 11% of the TP traffic of a 4-layer model) and
the loss statistics are O(s·b).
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

## 7. Tensor and sequence parallelism: what the measurements showed

The validation harness runs `torch.distributed.tensor.parallel` on the reference
model on gloo: pure TP over 2 and 4 ranks, TP + SP, with checkpointing and SDPA,
and 2-D meshes of FSDP2 × TP (4 ranks as 2 × 2, 8 ranks as 4 × 2 and 2 × 4) with
`fully_shard` over the `dp` mesh dimension. Every combination tried runs on gloo,
including `loss_parallel` and FSDP2 with TP-sharded DTensor parameters; nothing had
to be skipped. Parameters, gradients, optimizer state, saved activations,
FSDP's gathered buffers and every collective are compared with the model
(`results/cpu-gloo/validation.md`). The plan is Megatron-LM's: Q/K/V and the
MLP's first GEMM(s) column-parallel, the attention output and last MLP GEMM
row-parallel, embedding and (untied) LM head split along the vocabulary,
`loss_parallel` cross-entropy, `SequenceParallel` norms under SP.

What the measurements changed in `shardlab.model`:

* **SP activations** (Section 3): the gathered GEMM inputs are saved at full size
  by PyTorch. Before the fix the model was 2,359,296 bytes (10.7%) low on the
  GPT-2-style run with TP=2 and 3,538,944 bytes (32.1%) low with TP=4, which is
  exactly `(2L + 1)·sbh·(1 − 1/t)·4` bytes (with checkpointing only the LM-head
  term remains: `sbh(1 − 1/t)·4`).
* **TP communication** (Section 4): the embedding, LM-head and loss collectives,
  and under SP the norm-gradient all-reduces and the reduce-scatter/all-gather
  pairing of the embedding. Before: 16 all-reduces predicted where 21 (plus 25
  clipping scalars) were issued on the 4-layer model, i.e. the old model was
  8–16% low on TP traffic across the 18 TP runs. After: every (collective,
  process group) total in every TP run matches to the byte.
* **ZeRO-3 communication**: the root unit is gathered once, not twice. This one
  is not TP-specific; it was found because the harness now counts DP collectives
  too.
* **Gradient-reduction dtype**: with `MixedPrecision(param_dtype=bf16,
  reduce_dtype=float32)` the reduce-scatter carries fp32 gradients, twice what
  `bf16-mixed` assumed. `PrecisionPolicy.reduce_bytes` makes it explicit (default:
  the gradient dtype, which is FSDP's default when `reduce_dtype` is unset).
* **Embedding gradient transient**: the backward of PyTorch's vocab-parallel
  embedding produces a replicated, full-vocabulary `V × h` gradient on every TP
  rank, which is re-sharded afterwards (FSDP2 does this itself; the harness does
  it for pure TP). The model adds `V·h·g` to the transient gradients under TP. It
  is inferred from the gradient's measured placement, not from a peak-memory
  measurement (CPU has no allocator peak to read).

What the measurements showed about PyTorch's TP API (the harness avoids each; the
model assumes they are avoided):

* `PrepareModuleInput(..., use_local_output=True)` (or no `PrepareModuleInput`)
  on attention/MLP makes every column-parallel GEMM wrap its own replicated
  input, so each reduces its own input gradient: 5 all-reduces per Llama layer in
  backward (Q, K, V, W1, W3) instead of 2, and under SP all-reduces where
  reduce-scatters suffice. With `use_local_output=False` the gradients are summed
  as one `Partial` DTensor and reduced once.
* Under SP the norm weights' gradients stay `Partial` after backward. Without an
  explicit reduction every later use all-reduces them again: 72 all-reduces in
  our step (once in the gradient-norm computation, three times inside AdamW) where
  18 suffice. FSDP2 redistributes to the parameter's placement in its
  post-backward; for pure TP the harness does the same (`reconcile_tp_grads`).
* `torch.nn.utils.clip_grad_norm_` cannot stack norms of gradients that live on
  different meshes (TP-sharded DTensors next to replicated tensors); the harness
  reduces each norm over its own mesh and sums them.
* GPT-2's fused QKV weight needs Megatron's per-rank `[Q_r; K_r; V_r]` row layout
  before `ColwiseParallel`, or rank 0 gets all of Q and none of V.

**Remaining disagreements.** FSDP1 `FULL_SHARD` with (reentrant) activation
checkpointing all-gathers 48% more than modelled: the recomputation re-gathers every
layer unit but the last a second time in backward. FSDP2 with checkpointing matches
exactly, and the model does not distinguish FSDP1 from FSDP2. On loss equivalence, 7 of
18 TP runs exceed the "2× noise floor" criterion: the GPT-2 2-D runs at data-parallel
width 2 (about 6×, at the step-6 loss spike that also produces the floor) and Llama TP=4
(about 30× of a 3.8e-6 floor, one blip). Step-0 gradients of these configurations equal
single-process gradients to 1.4e-6 relative, so this is rounding amplified by the
training dynamics; a 2-way accumulation floor does not reorder the GEMM reductions that
TP does, so it is too optimistic as a reference for TP.

**Measured on gloo, not modelled:** gradient-norm scalars (one 4-byte all-reduce per
TP-sharded tensor, two on a 2-D mesh) and DDP's per-forward broadcast of module
buffers. **Not validated:** TP in bf16 (the harness runs TP in fp32 only), DDP or
ZeRO-1 combined with TP (the planner's `ddp+tp`, `zero1+tp` candidates; the harness
uses FSDP2 for the data-parallel dimension), Megatron-LM's `sp_regather` variant,
and TP step time.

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
