"""Process-group setup that works the same under torchrun, on CPU/gloo and CUDA/NCCL."""

from __future__ import annotations

import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist


def configure_gloo_loopback() -> None:
    """On macOS gloo picks an interface by resolving the hostname, which can hang.

    Pin it to loopback for single-machine runs unless the user chose otherwise.
    """
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")


def _init_method() -> str | None:
    """``SHARDLAB_INIT_METHOD`` (e.g. ``file:///tmp/x``) replaces ``env://``.

    The default ``env://`` rendezvous needs a TCP port picked ahead of time,
    which can race with other processes for it; tests use a file store.
    """
    return os.environ.get("SHARDLAB_INIT_METHOD") or None


def _pg_timeout() -> timedelta | None:
    """``SHARDLAB_PG_TIMEOUT`` (seconds) bounds every collective, so a stuck
    rank fails instead of hanging for PyTorch's default 10-30 minutes."""
    value = os.environ.get("SHARDLAB_PG_TIMEOUT")
    return timedelta(seconds=float(value)) if value else None


def init_from_env(backend: str) -> tuple[int, int, torch.device]:
    """Initialise from torchrun's environment variables; return (rank, world, device)."""
    if backend == "gloo":
        configure_gloo_loopback()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if backend == "nccl":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        if "MASTER_ADDR" not in os.environ:  # plain `python script.py`: single process
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ.setdefault("MASTER_PORT", "29599")
        if backend == "nccl":  # eager NCCL communicator bound to this rank's GPU
            dist.init_process_group(
                backend,
                rank=rank,
                world_size=world,
                device_id=device,
                init_method=_init_method(),
                timeout=_pg_timeout(),
            )
        else:
            dist.init_process_group(
                backend,
                rank=rank,
                world_size=world,
                init_method=_init_method(),
                timeout=_pg_timeout(),
            )
    return rank, world, device
