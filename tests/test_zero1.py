"""The from-scratch ZeRO-1 must reproduce single-process AdamW training."""

import copy
import math

import pytest
import torch
import torch.distributed as dist

from shardlab.configs import TransformerConfig
from shardlab.dist import init_from_env
from shardlab.nn.gpt import GPT
from shardlab.zero.zero1 import Zero1Optimizer
from tests.conftest import run_distributed

CFG = TransformerConfig("z", "gpt2", 2, 32, 4, 61, 128, max_seq_len=16)
ADAMW = (torch.optim.AdamW, {"lr": 1e-2, "betas": (0.9, 0.95), "weight_decay": 0.1,
                             "foreach": False})
SGD = (torch.optim.SGD, {"lr": 0.1, "momentum": 0.9, "weight_decay": 0.1, "foreach": False})
STEPS, MB = 4, 2
# SGD's update is linear in the gradient, so only fp32 summation order differs.
# Adam divides by sqrt(v): for gradients near zero a 1-ulp difference in the
# all-reduced gradient becomes a visible (but tiny vs. lr) parameter difference.
ATOL = {torch.optim.SGD: 1e-6, torch.optim.AdamW: 1e-4}


def batches(world: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(1)
    return [(torch.randint(0, CFG.vocab_size, (MB * world, 16), generator=g),
             torch.randint(0, CFG.vocab_size, (MB * world, 16), generator=g))
            for _ in range(STEPS)]


def reference(world: int, clip: float | None, optim=ADAMW) -> list[torch.Tensor]:  # type: ignore[no-untyped-def]
    torch.manual_seed(0)
    model = GPT(CFG)
    opt = optim[0](model.parameters(), **optim[1])
    for x, y in batches(world):
        opt.zero_grad()
        model(x, y).backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    return [p.detach().clone() for p in model.parameters()]


def _worker(rank: int, world: int, clip: float | None, optim, expected: list[torch.Tensor]  # type: ignore[no-untyped-def]
            ) -> None:
    init_from_env("gloo")
    torch.manual_seed(0)
    model = GPT(CFG)
    opt = Zero1Optimizer(model.parameters(), optim[0], max_grad_norm=clip, **optim[1])
    for x, y in batches(world):
        opt.zero_grad()
        model(x[rank * MB:(rank + 1) * MB], y[rank * MB:(rank + 1) * MB]).backward()
        opt.step()
    for p, e in zip(model.parameters(), expected, strict=True):
        torch.testing.assert_close(p.detach(), e, rtol=0, atol=ATOL[optim[0]])
    n = sum(p.numel() for p in model.parameters())
    if optim[0] is torch.optim.AdamW:
        # 1/N of AdamW's two fp32 moments (+ one scalar `step`).
        assert opt.state_bytes() == 2 * 4 * math.ceil(n / world) + 4
    else:
        assert opt.state_bytes() == 4 * math.ceil(n / world)  # momentum buffer
    # Parameters and gradients alias the flat buffers: no hidden copies.
    for p in model.parameters():
        assert p.untyped_storage().data_ptr() == opt.flat_param.untyped_storage().data_ptr()
        assert p.grad is not None
        assert p.grad.untyped_storage().data_ptr() == opt.flat_grad.untyped_storage().data_ptr()
    dist.destroy_process_group()


@pytest.mark.parametrize("optim", [SGD, ADAMW], ids=["sgd", "adamw"])
@pytest.mark.parametrize("world", [2, 3])
@pytest.mark.parametrize("clip", [None, 0.5])
def test_zero1_matches_single_process(world: int, clip: float | None, optim) -> None:  # type: ignore[no-untyped-def]
    # world=3 exercises padding (parameter count not divisible by 3).
    run_distributed(_worker, world, clip, optim, reference(world, clip, optim))


def test_zero1_world1_is_bitwise_adamw() -> None:
    expected = reference(1, None)
    torch.manual_seed(0)
    model = GPT(CFG)
    opt = Zero1Optimizer(model.parameters(), ADAMW[0], **ADAMW[1])  # no process group
    for x, y in batches(1):
        opt.zero_grad()
        model(x, y).backward()
        opt.step()
    for p, e in zip(model.parameters(), expected, strict=True):
        assert torch.equal(p.detach(), e)


def test_rejects_empty() -> None:
    m = copy.deepcopy(torch.nn.Linear(2, 2)).requires_grad_(False)
    with pytest.raises(ValueError):
        Zero1Optimizer(m.parameters())
