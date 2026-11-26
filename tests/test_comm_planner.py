import json

import pytest

from shardlab.cli import main as cli
from shardlab.configs import GPUS, MODELS
from shardlab.model import (
    OPTIMIZERS,
    PRECISIONS,
    Strategy,
    Topology,
    Workload,
    comm_volume,
    count_params,
    plan,
    step_flops,
)

CFG = MODELS["llama-7b"]
PSI = count_params(CFG).total
BF16 = PRECISIONS["bf16-mixed"]
W = Workload(micro_batch=1, seq_len=2048)


def vol(kind: str, n: int = 8, gpn: int = 8, **kw):  # type: ignore[no-untyped-def]
    return comm_volume(CFG, W.with_(**kw), BF16, Strategy(kind=kind), Topology(n, gpn))  # type: ignore[arg-type]


def test_ddp_ring_allreduce_volume() -> None:
    assert vol("ddp").by_op()["all-reduce"] == pytest.approx(2 * 7 / 8 * PSI * 2)


def test_zero1_and_zero2_match_ddp_zero3_is_1_5x_minus_root() -> None:
    ddp = vol("ddp").total
    assert vol("zero1").total == pytest.approx(ddp)
    assert vol("zero2").total == pytest.approx(ddp)
    # ZeRO's 3*Psi, except that FSDP keeps the root unit gathered into backward.
    root = count_params(CFG).root
    assert vol("zero3").total == pytest.approx(1.5 * ddp - 7 / 8 * root * 2)


def test_grad_accumulation_multiplies_fsdp_traffic_only() -> None:
    assert vol("ddp", grad_accum=4).total == pytest.approx(vol("ddp").total)
    assert vol("zero3", grad_accum=4).total == pytest.approx(4 * vol("zero3").total)


def test_hybrid_adds_small_inter_node_allreduce() -> None:
    cv = vol("hybrid", n=32, gpn=8)
    inter = [c for c in cv.collectives if c.group == "dp-inter"]
    assert len(inter) == 1 and inter[0].group_size == 4
    assert inter[0].payload_bytes == pytest.approx(PSI * 2 / 8)


def _tp(sp: bool = False, regather: bool = False, ckpt: bool = False, cfg=CFG):  # type: ignore[no-untyped-def]
    st = Strategy(kind="ddp", tp=8, sequence_parallel=sp, sp_regather=regather,
                  activation_checkpointing=ckpt)
    return comm_volume(cfg, W, BF16, st, Topology(8, 8))


def test_tensor_parallel_traffic() -> None:
    act = 2048 * 4096 * 2
    loss = 3 * 2048 * 4 * 2 * 7 / 8  # vocab-parallel cross-entropy statistics
    # 4 all-reduces per layer (Megatron-LM) + embedding output + LM-head input gradient.
    expected = (4 * CFG.n_layers + 2) * 2 * 7 / 8 * act + loss
    assert _tp().wire_bytes(group_prefix="tp") == pytest.approx(expected)
    # Checkpointing replays the two forward all-reduces of every layer.
    ck = _tp(ckpt=True).wire_bytes(group_prefix="tp")
    assert ck - _tp().wire_bytes(group_prefix="tp") == pytest.approx(
        2 * CFG.n_layers * 2 * 7 / 8 * act)


def test_sequence_parallel_moves_the_same_activation_bytes() -> None:
    act = 2048 * 4096 * 2
    sp = _tp(sp=True)
    # every all-reduce becomes an all-gather + reduce-scatter (half the wire bytes each) ...
    assert sp.by_op()["all-gather"] == pytest.approx((4 * CFG.n_layers + 2) * 7 / 8 * act)
    assert sp.by_op()["reduce-scatter"] == pytest.approx(sp.by_op()["all-gather"])
    # ... plus one all-reduce per RMSNorm weight gradient, and the loss statistics.
    norms = (2 * CFG.n_layers + 1) * CFG.hidden * 2 * 2 * 7 / 8
    assert sp.by_op()["all-reduce"] == pytest.approx(norms + 3 * 2048 * 4 * 2 * 7 / 8)
    # Megatron-style SP re-gathers the GEMM inputs in backward.
    extra = _tp(sp=True, regather=True).by_op()["all-gather"] - sp.by_op()["all-gather"]
    assert extra == pytest.approx((2 * CFG.n_layers + 1) * 7 / 8 * act)


def test_sequence_parallel_with_learned_positions_all_reduces_the_embedding() -> None:
    gpt = MODELS["gpt2-medium"]
    act = 2048 * gpt.hidden * 2
    sp = _tp(sp=True, cfg=gpt)
    big = [c for c in sp.collectives if c.payload_bytes == act]
    assert {(c.op, c.calls) for c in big} == {
        ("all-gather", 4 * gpt.n_layers + 2), ("reduce-scatter", 4 * gpt.n_layers + 1),
        ("all-reduce", 1)}


def test_flops_6nd_rule() -> None:
    f = step_flops(CFG, W, Strategy())
    pc = count_params(CFG)
    six_nd = 6 * (pc.per_layer_matmul * CFG.n_layers + CFG.vocab_size * CFG.hidden) * 2048
    attn = 3 * 4 * 2048**2 * CFG.hidden * CFG.n_layers
    assert f.model_flops == pytest.approx(six_nd + attn)
    ck = step_flops(CFG, W, Strategy(activation_checkpointing=True))
    assert 0.30 < ck.recompute_overhead < 0.34  # ~ one extra forward of the layers


def _plan(model: str, n: int, gpu: str, max_tp: int | None = None, seq: int = 2048):  # type: ignore[no-untyped-def]
    return plan(MODELS[model], Workload(seq_len=seq), BF16, OPTIMIZERS["adamw"],
                Topology(n, min(n, 8)), GPUS[gpu], max_tp=max_tp)


def test_7b_on_8x24gb_needs_full_shard_and_checkpointing() -> None:
    p = _plan("llama-7b", 8, "rtx4090-24g", max_tp=1)
    by = {c.strategy.label(): c for c in p.candidates}
    for label in ("ddp", "zero1", "zero2", "zero3", "ddp+ckpt", "zero1+ckpt", "zero2+ckpt"):
        assert not by[label].fits, label
    assert by["zero3+ckpt"].fits
    assert p.recommended is not None and p.recommended.strategy.label() == "zero3+ckpt"


def test_small_model_prefers_plain_ddp() -> None:
    p = _plan("gpt2-small", 8, "a100-80g", seq=1024)
    assert p.recommended is not None and p.recommended.strategy.label() == "ddp"


def test_nothing_fits() -> None:
    assert _plan("llama-70b", 1, "rtx4090-24g").recommended is None


def test_candidates_are_sorted_fitting_first() -> None:
    p = _plan("llama-13b", 16, "a100-80g")
    fits = [c.fits for c in p.candidates]
    assert fits == sorted(fits, reverse=True)
    kinds = {c.strategy.kind for c in p.candidates}
    assert "hybrid" in kinds  # two nodes


def test_cli_plan_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(["plan", "--model", "llama-7b", "--gpus", "8", "--gpu", "h100-80g"]) == 0
    out = capsys.readouterr().out
    assert "Recommended:" in out and "Assumptions:" in out
    assert cli(["plan", "--model", "llama-7b", "--gpus", "8", "--gpu", "rtx4090-24g",
                "--max-tp", "1", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["recommended"]["strategy"] == "zero3+ckpt"


def test_cli_explain_and_lists(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli(["explain", "--model", "llama-7b", "--gpus", "8", "--gpu", "a100-40g",
                "--strategy", "zero3", "--ckpt"]) == 0
    assert "TOTAL" in capsys.readouterr().out
    assert cli(["models"]) == 0 and cli(["gpus"]) == 0
    assert cli(["plan", "--model", "llama-70b", "--gpus", "1", "--gpu", "l4-24g"]) == 1


def test_fp32_gradient_reduction_doubles_bf16_dp_traffic() -> None:
    from dataclasses import replace

    fp32_reduce = replace(BF16, reduce_bytes=4)
    cv = comm_volume(CFG, W, fp32_reduce, Strategy(kind="zero3"), Topology(8, 8))
    rs = cv.by_op()["reduce-scatter"]
    assert rs == pytest.approx(2 * vol("zero3").by_op()["reduce-scatter"])
