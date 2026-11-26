from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.multiprocessing as mp

# Rendezvous through a file, not a pre-picked TCP port: picking a free port
# and binding it later races with every other process on the machine, and a
# lost race left two ranks waiting on each other forever.
PG_TIMEOUT_S = 120
SPAWN_DEADLINE_S = 600


def _entry(
    rank: int, fn: Callable[..., None], world: int, store: str, args: tuple[Any, ...]
) -> None:
    os.environ.update(
        SHARDLAB_INIT_METHOD=f"file://{store}",
        SHARDLAB_PG_TIMEOUT=str(PG_TIMEOUT_S),
        RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_RANK=str(rank),
    )
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    torch.set_num_threads(1)
    fn(rank, world, *args)


def run_distributed(fn: Callable[..., None], world: int, *args: Any) -> None:
    """Run ``fn(rank, world, *args)`` in ``world`` spawned processes (gloo, CPU).

    ``fn`` is responsible for init/destroy of the process group (so it can use
    shardlab's own initialisation). Any exception in a rank fails the test.
    """
    with tempfile.TemporaryDirectory() as tmp:
        ctx = mp.start_processes(
            _entry,
            args=(fn, world, os.path.join(tmp, "pg_store"), args),
            nprocs=world,
            join=False,
            start_method="spawn",
        )
        deadline = time.monotonic() + SPAWN_DEADLINE_S
        while not ctx.join(timeout=5):  # raises if any rank failed
            if time.monotonic() > deadline:
                for p in ctx.processes:
                    p.kill()
                raise TimeoutError(f"{world} ranks still running after {SPAWN_DEADLINE_S}s")
