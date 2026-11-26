"""Activation memory: the tensors autograd saves for backward.

Term-by-term derivation following Korthikanti et al., "Reducing Activation
Recomputation in Large Transformer Models" (2022), Section 4. With 16-bit
activations and dropout that paper's per-layer total is
``s*b*h*(34 + 5*a*s/h)`` bytes; here every term is kept separately so the
same code handles other dtypes, SwiGLU, grouped-query attention,
flash-style attention, tensor/sequence parallelism and checkpointing.

Notation: ``s`` sequence length, ``b`` micro-batch, ``h`` hidden size,
``a`` attention heads, ``f`` MLP inner size, ``t`` tensor-parallel degree.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shardlab.configs import TransformerConfig
from shardlab.model.policy import PrecisionPolicy, Strategy, Workload

FP32 = 4
INT64 = 8


@dataclass
class ActivationEstimate:
    """Activation bytes on one GPU."""

    per_layer: float  # one layer, nothing recomputed
    stored: float  # alive at the end of forward (what backward needs)
    recompute: float  # extra transient during backward when checkpointing
    logits_transient: float  # fp32 logits/grad buffers around the loss
    terms: dict[str, float] = field(default_factory=dict)

    @property
    def peak(self) -> float:
        return self.stored + self.recompute + self.logits_transient


def gathered_input_split(st: Strategy) -> int:
    """Divisor of the saved input of a column-parallel GEMM (QKV, MLP-in, LM head).

    Without SP that input is replicated (1). With SP it is all-gathered before the GEMM;
    PyTorch's DTensor saves the gathered tensor (1), Megatron-LM saves the local shard
    and gathers again in backward (t).
    """
    return st.tp if st.sequence_parallel and st.sp_regather else 1


def layer_terms(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy, st: Strategy
                ) -> dict[str, float]:
    """Bytes saved by one transformer layer, keyed by the tensor that is saved."""
    s, b, h = w.seq_len, w.micro_batch, cfg.hidden
    a, f = cfg.n_heads, cfg.ffn_hidden
    t = st.tp
    act = prec.activation_bytes
    sbh = s * b * h
    # Terms that live in the non-tensor-parallel region are replicated across TP
    # ranks unless sequence parallelism splits them along the sequence.
    rep = t if st.sequence_parallel else 1
    gemm_in = gathered_input_split(st)

    terms: dict[str, float] = {}
    terms["norm1 input"] = sbh * act / rep
    terms["qkv input (norm1 out)"] = sbh * act / gemm_in
    if w.attention == "eager":
        # Q, K, V at full head count (GQA heads are materialised before the matmul).
        terms["q, k, v"] = 3 * sbh * act / t
        terms["softmax output (a*s^2*b)"] = a * s * s * b * act / t
    else:
        kv_frac = cfg.kv_heads / a
        terms["q, k, v"] = (1 + 2 * kv_frac) * sbh * act / t
        terms["attention logsumexp"] = a * s * b * FP32 / t
    terms["out-proj input"] = sbh * act / t
    terms["norm2 input"] = sbh * act / rep
    terms["mlp input (norm2 out)"] = sbh * act / gemm_in
    if cfg.arch == "gpt2":
        terms["gelu input + fc2 input"] = 2 * s * b * f * act / t
    else:
        terms["swiglu: gate, silu(gate), up, down input"] = 4 * s * b * f * act / t
    # LayerNorm keeps mean and 1/std in fp32; RMSNorm keeps only 1/rms.
    stats_per_norm = 2 if cfg.arch == "gpt2" else 1
    terms["norm statistics"] = 2 * stats_per_norm * s * b * FP32 / rep
    if w.dropout:
        terms["residual dropout masks"] = 2 * sbh * w.dropout_mask_bytes / rep
        if w.attention == "eager":
            per_elem = w.dropout_mask_bytes + act
            terms["attention dropout mask + output"] = a * s * s * b * per_elem / t
    return terms


def head_terms(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy, st: Strategy
               ) -> dict[str, float]:
    """Embedding/final-norm/LM-head/loss bytes saved outside the transformer blocks."""
    s, b, h = w.seq_len, w.micro_batch, cfg.hidden
    t = st.tp
    act = prec.activation_bytes
    rep = t if st.sequence_parallel else 1
    stats_per_norm = 2 if cfg.arch == "gpt2" else 1
    return {
        "token ids + targets": 2 * s * b * INT64,
        "final norm input": s * b * h * act / rep,
        "final norm statistics": stats_per_norm * s * b * FP32 / rep,
        "lm-head input": s * b * h * act / gathered_input_split(st),
        # Cross-entropy upcasts logits to fp32 and saves log-softmax output
        # (vocab-parallel under TP).
        "log-softmax output (fp32)": s * b * cfg.vocab_size * FP32 / t,
    }


def activation_memory(cfg: TransformerConfig, w: Workload, prec: PrecisionPolicy,
                      st: Strategy) -> ActivationEstimate:
    lt = layer_terms(cfg, w, prec, st)
    ht = head_terms(cfg, w, prec, st)
    per_layer = sum(lt.values())
    head = sum(ht.values())
    s, b, h = w.seq_len, w.micro_batch, cfg.hidden
    rep = st.tp if st.sequence_parallel else 1
    if st.activation_checkpointing:
        # Full per-layer recomputation: keep only each layer's input; during
        # backward one layer's activations are rebuilt at a time.
        boundary = s * b * h * prec.activation_bytes / rep
        stored = cfg.n_layers * boundary + head
        recompute = per_layer
        terms = {"layer inputs (checkpoints)": cfg.n_layers * boundary, **ht}
    else:
        stored = cfg.n_layers * per_layer + head
        recompute = 0.0
        terms = {f"{k} x{cfg.n_layers}": v * cfg.n_layers for k, v in lt.items()} | ht
    # Forward: 16-bit logits + fp32 copy coexist briefly; backward: fp32 grad of logits.
    logits_transient = s * b * cfg.vocab_size * (prec.activation_bytes + FP32) / st.tp
    return ActivationEstimate(
        per_layer=per_layer,
        stored=stored,
        recompute=recompute,
        logits_transient=logits_transient,
        terms=terms,
    )
