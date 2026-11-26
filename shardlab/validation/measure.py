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
from torch.utils._python_dispatch import TorchDispatchMode


def local(t: Tensor) -> Tensor:
    """The rank-local tensor behind a DTensor (FSDP2 shards, TP), or the result buffer behind
    an ``AsyncCollectiveTensor`` (pending TP redistribution); other tensors unchanged."""
    for attr in ("_local_tensor", "elem"):
        inner = getattr(t, attr, None)
        if isinstance(inner, Tensor):
            return local(inner)
    return t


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
        for t in _fsdp2_unsharded(fp):  # DTensors (on the TP mesh) under 2-D TP x FSDP2
            st = local(t).untyped_storage()
            if st.nbytes() > 0:
                ptrs.add(st.data_ptr())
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


# --------------------------------------------------------------------------------------
# Communication: count the bytes every collective moves during a training step.
# --------------------------------------------------------------------------------------

_FUNCOL = torch.ops._c10d_functional
_C10D = torch.ops.c10d

#: Collective ops -> normalised kind. Functional collectives (what DTensor and tensor
#: parallelism use) and the in-place c10d ops behind ``torch.distributed.*`` (what FSDP,
#: DDP's reducer and ``shardlab.zero`` use) both pass through the dispatcher.
_KIND: dict[Any, str] = {
    _FUNCOL.all_reduce: "all-reduce",
    _FUNCOL.all_reduce_coalesced: "all-reduce",
    _FUNCOL.all_gather_into_tensor: "all-gather",
    _FUNCOL.all_gather_into_tensor_coalesced: "all-gather",
    _FUNCOL.reduce_scatter_tensor: "reduce-scatter",
    _FUNCOL.reduce_scatter_tensor_coalesced: "reduce-scatter",
    _FUNCOL.all_to_all_single: "all-to-all",
    _FUNCOL.broadcast: "broadcast",
    _C10D.allreduce_: "all-reduce",
    _C10D.allreduce_coalesced_: "all-reduce",
    _C10D._allgather_base_: "all-gather",
    _C10D.allgather_: "all-gather",
    _C10D.allgather_into_tensor_coalesced_: "all-gather",
    _C10D._reduce_scatter_base_: "reduce-scatter",
    _C10D.reduce_scatter_: "reduce-scatter",
    _C10D.reduce_scatter_tensor_coalesced_: "reduce-scatter",
    _C10D.alltoall_base_: "all-to-all",
    _C10D.broadcast_: "broadcast",
}


def _nbytes(ts: Any) -> int:
    if isinstance(ts, Tensor):
        return ts.numel() * ts.element_size()
    if isinstance(ts, (list, tuple)):
        return sum(_nbytes(t) for t in ts)
    return 0


def _group_ranks(group: Any) -> tuple[int, ...]:
    import torch.distributed as dist
    from torch.distributed.distributed_c10d import ProcessGroup, _resolve_process_group

    if isinstance(group, str):
        pg = _resolve_process_group(group)  # type: ignore[arg-type]
    elif isinstance(group, ProcessGroup):
        pg = group
    else:  # TorchScript box around a ProcessGroup (c10d ops)
        pg = ProcessGroup.unbox(group)
    return tuple(dist.get_process_group_ranks(pg))


@dataclass
class CollectiveCall:
    op: str  # all-reduce | all-gather | reduce-scatter | broadcast | all-to-all
    ranks: tuple[int, ...]  # global ranks of the process group
    payload_bytes: int  # logical full-tensor size: AR input, AG output, RS input
    dtype: str
    shape: tuple[int, ...]  # of the (first) input tensor


def _describe(func: Any, args: tuple[Any, ...]) -> CollectiveCall | None:
    packet = getattr(func, "_overloadpacket", None)
    kind = _KIND.get(packet)
    if kind is None:
        return None
    name = packet.__name__  # type: ignore[union-attr]
    first = args[0]
    t0 = first if isinstance(first, Tensor) else next(
        (t for t in _flatten(first) if isinstance(t, Tensor)), None)
    dtype = str(t0.dtype).replace("torch.", "") if t0 is not None else "?"
    shape = tuple(t0.shape) if t0 is not None else ()
    if packet in (_FUNCOL.all_reduce, _FUNCOL.all_reduce_coalesced):
        group, payload = args[2], _nbytes(args[0])
    elif packet in (_FUNCOL.all_gather_into_tensor, _FUNCOL.all_gather_into_tensor_coalesced):
        group, payload = args[2], _nbytes(args[0]) * int(args[1])
    elif packet in (_FUNCOL.reduce_scatter_tensor, _FUNCOL.reduce_scatter_tensor_coalesced,
                    _FUNCOL.all_to_all_single):
        group, payload = args[3], _nbytes(args[0])
    elif packet is _FUNCOL.broadcast:
        group, payload = args[2], _nbytes(args[0])
    elif name in ("allreduce_", "allreduce_coalesced_", "broadcast_"):
        group, payload = args[1], _nbytes(args[0])
    else:  # c10d (output, input, group, ...) ops: the payload is the larger side
        group, payload = args[2], max(_nbytes(args[0]), _nbytes(args[1]))
    return CollectiveCall(kind, _group_ranks(group), payload, dtype, shape)


def _flatten(x: Any) -> list[Any]:
    if isinstance(x, (list, tuple)):
        return [y for e in x for y in _flatten(e)]
    return [x]


class CollectiveCounter(TorchDispatchMode):
    """Records every collective issued while active, with its payload and process group.

    DTensor ops (tensor parallelism, FSDP2 under TP) are let through first so they
    desugar into the functional collectives that are counted, as PyTorch's own
    ``CommDebugMode`` does. Bytes are the logical payload of each call; per-rank wire
    bytes follow from the op and the group size (ring algorithms, as in the model).
    """

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[CollectiveCall] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        from torch.distributed.tensor import DTensor

        if any(t is DTensor for t in types):
            return NotImplemented
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        call = _describe(func, args)
        if call is not None:
            self.calls.append(call)
        return out

    def summary(self) -> list[dict[str, Any]]:
        """Calls aggregated by (op, group, dtype, input shape): count and total bytes."""
        agg: dict[tuple[str, tuple[int, ...], str, tuple[int, ...], int], int] = {}
        for c in self.calls:
            k = (c.op, c.ranks, c.dtype, c.shape, c.payload_bytes)
            agg[k] = agg.get(k, 0) + 1
        return [{"op": op, "ranks": list(r), "dtype": dt, "shape": list(shape), "calls": n,
                 "payload_bytes": size, "total_bytes": n * size}
                for (op, r, dt, shape, size), n in sorted(agg.items())]
