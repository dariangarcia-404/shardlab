"""End-to-end: run the validation training script under DDP/FSDP on 2 CPU ranks and
check measured per-rank bytes against the model and losses against single-process."""

import json
from pathlib import Path

import pytest

from shardlab.validation import report, train
from tests.conftest import run_distributed

TINY = ["--layers", "2", "--hidden", "64", "--heads", "4", "--vocab", "128", "--seq-len", "32",
        "--micro-batch", "2", "--steps", "4", "--threads", "1"]


def _worker(rank: int, world: int, argv: list[str]) -> None:
    train.main(argv)


def _run(tmp: Path, strategy: str, world: int, *extra: str) -> dict:  # type: ignore[type-arg]
    argv = ["--strategy", strategy, "--out", str(tmp), *TINY, *extra]
    if strategy == "single":
        argv += ["--ref-world", "2"]
    run_distributed(_worker, world, argv)
    name = train.run_name(train.parse_args(argv), world)
    return json.loads((tmp / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def single(tmp_path_factory: pytest.TempPathFactory) -> dict:  # type: ignore[type-arg]
    return _run(tmp_path_factory.mktemp("single"), "single", 1)


@pytest.mark.parametrize("strategy,extra", [
    ("ddp", ()),
    ("zero1", ()),
    ("fsdp_grad_op", ()),
    ("fsdp_full", ()),
    ("fsdp_full", ("--ckpt",)),
    ("fsdp_full", ("--arch", "llama", "--attn", "sdpa")),
    ("fsdp2_grad_op", ()),
    ("fsdp2_full", ()),
])
def test_measured_bytes_match_model(tmp_path: Path, single: dict, strategy: str,  # type: ignore[type-arg]
                                    extra: tuple[str, ...]) -> None:
    rec = _run(tmp_path, strategy, 2, *extra)
    cmp = report.compare(rec)
    for q, v in cmp["quantities"].items():
        # Only FSDP padding and the optimizer's scalar `step` tensors are unmodelled.
        assert abs(v["rel_error"]) < 2e-3, (q, v)
    # Every collective of the step against the communication model (FSDP padding aside).
    comm = cmp["comm"]["by_op_group"]
    if strategy == "fsdp_full" and "--ckpt" in extra:
        # Known, unmodelled: FSDP1 + reentrant checkpointing re-gathers every layer but the
        # last a second time in backward (FSDP2 does not). Reduce-scatters still match.
        assert comm["all-gather dp"]["rel_error"] > 0.1
        assert abs(comm["reduce-scatter dp"]["rel_error"]) < 2e-3
    else:
        assert cmp["comm"]["worst_abs_error"] < 2e-3, comm
    if "--arch" not in extra:
        diffs = [abs(a - b) for a, b in zip(rec["losses"], single["losses"], strict=True)]
        assert max(diffs) < 1e-5, diffs


def test_fsdp2_hybrid_on_4_ranks(tmp_path: Path) -> None:
    rec = _run(tmp_path, "fsdp2_hybrid", 4)
    assert report.compare(rec)["worst_abs_error"] < 2e-3
