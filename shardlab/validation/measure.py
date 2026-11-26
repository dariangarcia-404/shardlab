"""Measure what is actually allocated on a rank by inspecting tensors.

Process RSS on CPU is dominated by allocator caching and library state, so it
cannot validate a memory model. Instead we walk the tensors that a training
step keeps alive and sum their *storage* sizes, de-duplicating storages that
are shared between views (e.g. FSDP's per-parameter views into a FlatParameter,
or DDP gradients that are views into communication buckets).

Both FSDP APIs are understood: FSDP1 (``FullyShardedDataParallel``, one
FlatParameter per wrapped unit) and FSDP2 (``fully_shard``, per-parameter
DTensor shards). The FSDP internals touched here are private attributes, read
only, and isolated in the ``_fsdp*`` helpers.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn


def local(t: Tensor) -> Tensor:
    """The rank-local tensor behind a DTensor (FSDP2 shards); other tensors unchanged."""
    inner = getattr(t, "_local_tensor", None)
    return inner if isinstance(inner, Tensor) else t


def unique_storage_bytes(tensors: Iterable[Tensor | None]) -> int:
    seen: dict[int, int] = {}
    for t in tensors:
        if t is None:
            continue
        st = local(t).untyped_storage()
        if st.nbytes() == 0:
            continue
        seen[st.data_ptr()] = max(seen.get(st.data_ptr(), 0), st.nbytes())
    return sum(seen.values())


def _fsdp2_params(model: nn.Module) -> list[Any]:
    """FSDPParam objects of every ``fully_shard``-ed module (FSDP2)."""
    out = []
    for m in model.modules():
        get_state = getattr(m, "_get_fsdp_state", None)
        if get_state is None:
            continue
        group = getattr(get_state(), "_fsdp_param_group", None)
        if group is not None:
            out += list(group.fsdp_params)
    return out


def _fsdp2_unsharded(fp: Any) -> list[Tensor]:
    """Tensors holding an FSDP2 parameter's all-gathered (unsharded) data."""
    ts = [t for t in getattr(fp, "all_gather_outputs", []) or [] if isinstance(t, Tensor)]
    up = getattr(fp, "_unsharded_param", None)
    if isinstance(up, Tensor):
        ts.append(up)
    return ts


def _fsdp_handles(model: nn.Module) -> list[Any]:
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:  # pragma: no cover
        return []
    handles = []
    for m in FSDP.fsdp_modules(model):
        h = getattr(m, "_handle", None)
        if h is not None:
            handles.append(h)
    return handles


def param_bytes(model: nn.Module) -> int:
    """Bytes of parameter storage resident on this rank (sharded if FSDP)."""
    tensors: list[Tensor] = []
    for h in _fsdp_handles(model):
        fp = h.flat_param
        tensors.append(getattr(fp, "_local_shard", fp))
    if tensors:
        # Any parameters not managed by FSDP (should be none) are added too.
        managed = {id(h.flat_param) for h in _fsdp_handles(model)}
        tensors += [p for p in model.parameters() if id(p) not in managed]
        return unique_storage_bytes(tensors)
    return unique_storage_bytes(model.parameters())


def grad_bytes(model: nn.Module) -> int:
    return unique_storage_bytes(p.grad for p in model.parameters())


def optimizer_state_bytes(opt: torch.optim.Optimizer) -> int:
    tensors: list[Tensor] = []
    for state in opt.state.values():
        tensors += [v for v in state.values() if isinstance(v, Tensor)]
    return unique_storage_bytes(tensors)


def fsdp_unsharded_param_bytes(model: nn.Module) -> int:
    """Bytes held in FSDP's unsharded (all-gathered) parameter buffers right now."""
    # FSDP frees this buffer by resizing its storage to 0 when it reshards, so the
    # storage size tells whether the unit is currently gathered.
    fsdp1: list[Tensor | None] = [getattr(h.flat_param, "_full_param_padded", None)
                                  for h in _fsdp_handles(model)]
    fsdp2: list[Tensor | None] = [t for fp in _fsdp2_params(model) for t in _fsdp2_unsharded(fp)]
    return unique_storage_bytes(fsdp1 + fsdp2)


def _param_and_buffer_storages(model: nn.Module) -> set[int]:
    ptrs: set[int] = set()
    for t in list(model.parameters()) + list(model.buffers()):
        ptrs.add(local(t).untyped_storage().data_ptr())
    for fp in _fsdp2_params(model):
        for t in _fsdp2_unsharded(fp):
            if t.untyped_storage().nbytes() > 0:
                ptrs.add(t.untyped_storage().data_ptr())
    for h in _fsdp_handles(model):
        flat = h.flat_param
        for buf in (flat, getattr(flat, "_local_shard", None),
                    getattr(flat, "_full_param_padded", None), getattr(flat, "_mp_shard", None)):
            if buf is not None and buf.untyped_storage().nbytes() > 0:
                ptrs.add(buf.untyped_storage().data_ptr())
    return ptrs


@dataclass
class SavedTensorTracker:
    """Records every tensor autograd saves for backward during a forward pass.

    Parameters and buffers are excluded (they are counted elsewhere); storages
    shared between several saved views are counted once. ``by_dtype`` and
    ``shapes`` exist to make mismatches with the analytical model debuggable.
    """

    model: nn.Module
    storages: dict[int, int] = field(default_factory=dict)
    by_dtype: dict[str, int] = field(default_factory=dict)
    shapes: list[tuple[tuple[int, ...], str]] = field(default_factory=list)
    _exclude: set[int] = field(default_factory=set)

    def _pack(self, t: Tensor) -> Tensor:
        st = local(t).untyped_storage()
        ptr = st.data_ptr()
        if st.nbytes() == 0:
            return t
        if ptr in self._exclude:
            return t
        # FSDP unshards lazily, so refresh the exclusion set on a miss.
        if ptr not in self.storages:
            self._exclude = _param_and_buffer_storages(self.model)
            if ptr in self._exclude:
                return t
            self.storages[ptr] = st.nbytes()
            key = str(t.dtype).replace("torch.", "")
            self.by_dtype[key] = self.by_dtype.get(key, 0) + st.nbytes()
            self.shapes.append((tuple(t.shape), key))
        return t

    @staticmethod
    def _unpack(t: Tensor) -> Tensor:
        return t

    @property
    def total_bytes(self) -> int:
        return sum(self.storages.values())

    @contextmanager
    def track(self):  # type: ignore[no-untyped-def]
        self.storages.clear()
        self.by_dtype.clear()
        self.shapes.clear()
        self._exclude = _param_and_buffer_storages(self.model)
        with torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack):
            yield self
