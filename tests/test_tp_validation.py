"""End-to-end tensor parallelism: train under parallelize_module on CPU ranks and check
measured per-rank bytes, every collective's bytes, and the loss against the model and
single-process training."""

import json
from pathlib import Path

import pytest

from shardlab.validation import report, train
from tests.conftest import run_distributed
from tests.test_fsdp_validation import TINY


def _worker(rank: int, world: int, argv: list[str]) -> None:
    train.main(argv)


def _run(tmp: Path, strategy: str, world: int, *extra: str) -> dict:  # type: ignore[type-arg]
    argv = ["--strategy", strategy, "--out", str(tmp), *TINY, *extra]
    run_distributed(_worker, world, argv)
    name = train.run_name(train.parse_args(argv), world)
    return json.loads((tmp / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def single(tmp_path_factory: pytest.TempPathFactory) -> dict:  # type: ignore[type-arg]
    return _run(tmp_path_factory.mktemp("single"), "single", 1)  # one TP group's batch


@pytest.mark.parametrize("world,strategy,extra", [
    (2, "tp", ()),
    (2, "tp", ("--sp",)),
    (2, "tp", ("--sp", "--ckpt")),
    (2, "tp", ("--sp", "--arch", "llama", "--kv-heads", "2")),
    (4, "fsdp2_full", ("--tp", "2", "--sp")),
])
def test_tensor_parallel_matches_model(tmp_path: Path, single: dict,  # type: ignore[type-arg]
                                       world: int, strategy: str,
                                       extra: tuple[str, ...]) -> None:
    rec = _run(tmp_path, strategy, world, *extra)
    cmp = report.compare(rec)
    for q, v in cmp["quantities"].items():
        assert abs(v["rel_error"]) < 2e-3, (q, v)  # only AdamW's `step` scalars are extra
    comm = cmp["comm"]
    assert comm["worst_abs_error"] < 1e-9, comm["by_op_group"]  # every collective, exactly
    assert comm["by_op_group"]  # something was measured
    if "--arch" not in extra and world == 2:  # same global batch as the single process
        diffs = [abs(a - b) for a, b in zip(rec["losses"], single["losses"], strict=True)]
        assert max(diffs) < 1e-5, diffs


def test_fused_qkv_permutation_gives_each_rank_its_own_heads() -> None:
    import torch

    from shardlab.configs import TransformerConfig

    cfg = TransformerConfig("t", "gpt2", 1, 8, 4, 16, 32, max_seq_len=4)
    lin = torch.nn.Linear(8, 24)
    with torch.no_grad():
        lin.weight.copy_(torch.arange(24.0)[:, None].expand(24, 8))
    train._permute_fused_qkv(lin, cfg, tp=2)
    rows = lin.weight[:, 0].long().tolist()
    # Q rows 0-7, K 8-15, V 16-23; rank 0 gets heads 0-1 of each, rank 1 heads 2-3.
    assert rows == [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19,
                    4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]


def _grad_worker(rank: int, world: int, argv: list[str]) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.parallel import loss_parallel

    from shardlab.dist import init_from_env
    from shardlab.nn.gpt import GPT

    a = train.parse_args(argv)
    rank, world, dev = init_from_env("gloo")
    cfg = train.model_config(a)
    tp = train.tp_degree(a, world)
    b = a.micro_batch
    x_all, y_all = train.MarkovTokens(cfg.vocab_size, 0).batch(0, b * (world // tp),
                                                               cfg.max_seq_len)
    torch.manual_seed(0)
    ref = GPT(cfg)
    ref(x_all, y_all).backward()
    torch.manual_seed(0)
    model, _ = train.wrap(GPT(cfg), a, dev, world)
    r = rank // tp
    with loss_parallel():
        model(x_all[r * b:(r + 1) * b].contiguous(), y_all[r * b:(r + 1) * b].contiguous()
              ).backward()
    if a.strategy == "tp":
        train.reconcile_tp_grads(model)
    for (name, p), q in zip(model.named_parameters(), ref.parameters(), strict=True):
        g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
        assert g.shape == q.grad.shape, name
        if "qkv" not in name:  # (fused QKV rows are permuted; covered by the loss tests)
            rel = ((g - q.grad).norm() / q.grad.norm()).item()
            assert rel < 1e-5, (name, rel)
    dist.destroy_process_group()


@pytest.mark.parametrize("world,argv", [
    (4, ["--strategy", "fsdp2_full", "--tp", "2", "--sp"]),
    (2, ["--strategy", "tp", "--sp", "--arch", "llama", "--kv-heads", "2"]),
])
def test_tp_gradients_equal_single_process(world: int, argv: list[str]) -> None:
    """Step-0 gradients (gathered over TP and FSDP shards) equal single-process gradients:
    the loss-curve deviations of 2-D runs at a loss spike are amplified rounding."""
    run_distributed(_grad_worker, world, [*argv, *TINY])
