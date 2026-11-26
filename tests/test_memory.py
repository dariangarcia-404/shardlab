"""Memory formulas against hand-computed cases from the ZeRO and Korthikanti et al. papers."""

import pytest

from shardlab.configs import MODELS, TransformerConfig
from shardlab.model import (
    OPTIMIZERS,
    PRECISIONS,
    Assumptions,
    Strategy,
    Topology,
    Workload,
    activation_memory,
    count_params,
    memory_breakdown,
)

BF16 = PRECISIONS["bf16-mixed"]
FP32 = PRECISIONS["fp32"]
ADAMW = OPTIMIZERS["adamw"]
W = Workload(micro_batch=1, seq_len=2048)
CFG = MODELS["llama-7b"]
PSI = count_params(CFG).total


def states(kind: str, n: int, prec=BF16, opt=ADAMW):  # type: ignore[no-untyped-def]
    return memory_breakdown(CFG, W, prec, opt, Strategy(kind=kind), Topology(n, n))  # type: ignore[arg-type]


def test_ddp_is_16_bytes_per_param() -> None:
    # ZeRO paper, Sec. 3.1: 2 + 2 + K with K = 12 for mixed-precision Adam.
    assert states("ddp", 8).model_states == 16 * PSI


@pytest.mark.parametrize("n", [2, 8, 64])
def test_zero_stages_match_paper(n: int) -> None:
    z1, z2, z3 = states("zero1", n), states("zero2", n), states("zero3", n)
    assert z1.model_states == pytest.approx(4 * PSI + 12 * PSI / n)  # P_os
    # FSDP keeps sharded fp32 grads: persistent states 16*Psi/N; the bf16 params
    # are all-gathered for the whole fwd+bwd, i.e. 2*Psi transient (paper: 2Psi + 14Psi/N).
    assert z2.model_states == pytest.approx(16 * PSI / n)
    assert z2.unsharded_params == pytest.approx(2 * PSI)
    assert z3.model_states == pytest.approx(16 * PSI / n)  # P_os+g+p
    pc = count_params(CFG)
    assert z3.unsharded_params == pytest.approx(2 * (pc.root + 2 * pc.per_layer))


def test_zero_paper_figure1_example() -> None:
    # Psi = 7.5B, N_d = 64, K = 12: 120 GB, 31.4 GB, 16.6 GB, 1.9 GB.
    psi, n = 7.5e9, 64
    assert 16 * psi / 1e9 == pytest.approx(120)
    assert (4 * psi + 12 * psi / n) / 1e9 == pytest.approx(31.4, abs=0.05)
    assert (2 * psi + 14 * psi / n) / 1e9 == pytest.approx(16.6, abs=0.05)
    assert 16 * psi / n / 1e9 == pytest.approx(1.9, abs=0.05)


def test_fp32_ddp_and_full_shard() -> None:
    assert states("ddp", 4, FP32).model_states == 16 * PSI  # 4 + 4 + 8
    z3 = states("zero3", 4, FP32)
    assert z3.params == z3.grads == 4 * PSI / 4
    assert z3.optimizer_states == 8 * PSI / 4


def test_adam8bit_state() -> None:
    m = states("zero3", 8, opt=OPTIMIZERS["adam8bit"])
    assert m.optimizer_states == pytest.approx((2 + 8 / 2048) * PSI / 8)


def test_hybrid_shards_within_node_only() -> None:
    st = Strategy(kind="hybrid")
    m = memory_breakdown(CFG, W, BF16, ADAMW, st, Topology(32, 8))
    assert m.shard_group == 8
    assert m.model_states == pytest.approx(16 * PSI / 8)


def test_single_gpu_fsdp_has_no_unsharded_copies() -> None:
    m = states("zero3", 1)
    assert m.unsharded_params == m.unsharded_grads == 0


# ---- activations: Korthikanti et al. 2022, Sec. 4 -------------------------
GPT_LIKE = TransformerConfig("k", "gpt2", 24, 2048, 16, 51200, 4 * 2048, max_seq_len=2048)


def _korthikanti(cfg: TransformerConfig, s: int, b: int, t: int = 1, sp: bool = False) -> float:
    # Sequence parallelism as in the paper (Megatron-LM): GEMM inputs are kept sharded.
    h, a = cfg.hidden, cfg.n_heads
    if sp:
        return s * b * h / t * (34 + 5 * a * s / h)
    return s * b * h * (10 + 24 / t + 5 * a * s / (h * t))


def _norm_stats(cfg: TransformerConfig, s: int, b: int, rep: int = 1) -> float:
    # The paper ignores LayerNorm's fp32 mean/rstd (2 floats per token per norm).
    return 2 * 2 * s * b * 4 / rep


@pytest.mark.parametrize("t,sp", [(1, False), (2, False), (8, False), (8, True)])
def test_per_layer_activations_match_paper(t: int, sp: bool) -> None:
    w = Workload(micro_batch=2, seq_len=2048, attention="eager", dropout=True)
    act = activation_memory(GPT_LIKE, w, BF16, Strategy(tp=t, sequence_parallel=sp,
                                                        sp_regather=sp))
    s, b = w.seq_len, w.micro_batch
    expected = _korthikanti(GPT_LIKE, s, b, t, sp) + _norm_stats(GPT_LIKE, s, b, t if sp else 1)
    assert act.per_layer == pytest.approx(expected)


def test_pytorch_sequence_parallel_saves_gathered_gemm_inputs() -> None:
    # parallelize_module's SP saves the all-gathered QKV and MLP inputs (2 full sbh per
    # layer, 2 bytes each) instead of the 2sbh/t the paper assumes; measured on gloo.
    t, s, b, h = 8, 2048, 2, GPT_LIKE.hidden
    w = Workload(micro_batch=b, seq_len=s, attention="eager", dropout=True)
    torch_sp = activation_memory(GPT_LIKE, w, BF16, Strategy(tp=t, sequence_parallel=True))
    paper_sp = activation_memory(GPT_LIKE, w, BF16, Strategy(tp=t, sequence_parallel=True,
                                                             sp_regather=True))
    assert torch_sp.per_layer - paper_sp.per_layer == pytest.approx(2 * s * b * h * 2 * (1 - 1 / t))
    head = torch_sp.terms["lm-head input"] - paper_sp.terms["lm-head input"]
    assert head == pytest.approx(s * b * h * 2 * (1 - 1 / t))


def test_flash_attention_drops_quadratic_term() -> None:
    w = Workload(micro_batch=1, seq_len=4096, attention="flash")
    act = activation_memory(GPT_LIKE, w, BF16, Strategy())
    s, b, h, a = 4096, 1, GPT_LIKE.hidden, GPT_LIKE.n_heads
    # 32*sbh bytes without dropout masks (34 - 2), plus logsumexp and norm stats.
    expected = 32 * s * b * h + a * s * b * 4 + _norm_stats(GPT_LIKE, s, b)
    assert act.per_layer == pytest.approx(expected)


def test_checkpointing_keeps_layer_inputs_only() -> None:
    w = Workload(micro_batch=1, seq_len=2048)
    full = activation_memory(CFG, w, BF16, Strategy())
    ck = activation_memory(CFG, w, BF16, Strategy(activation_checkpointing=True))
    head = full.stored - CFG.n_layers * full.per_layer
    assert ck.stored == pytest.approx(CFG.n_layers * 2048 * CFG.hidden * 2 + head)
    assert ck.recompute == pytest.approx(full.per_layer)
    assert ck.stored < full.stored / 10


def test_fragmentation_and_reserve_are_explicit() -> None:
    a0 = Assumptions(fragmentation=0.0, runtime_reserve_gib=0.0)
    m0 = memory_breakdown(CFG, W, BF16, ADAMW, Strategy(kind="zero3"), Topology(8, 8), a0)
    assert m0.total == pytest.approx(m0.model_states + m0.activations + m0.temporary)
    m1 = memory_breakdown(CFG, W, BF16, ADAMW, Strategy(kind="zero3"), Topology(8, 8))
    assert m1.total - m0.total == pytest.approx(
        0.10 * (m0.activations + m0.temporary) + 2**30)
