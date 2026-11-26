"""ZeRO stage 1, from scratch, on plain ``torch.distributed`` collectives.

Each of ``N`` data-parallel ranks keeps a full copy of the parameters and
gradients but only ``1/N`` of the optimizer state. One step is::

    backward            every rank: full local gradient in a flat buffer
    reduce-scatter      rank r receives sum over ranks of gradient shard r
    (clip)              global grad-norm = sqrt(all_reduce(sum of shard norms^2))
    optimizer.step      rank r updates parameter shard r with its state shard
    all-gather          every rank receives every updated shard

Communication: reduce-scatter + all-gather = the same 2*Psi*(N-1)/N bytes per
rank as DDP's all-reduce (ZeRO paper, Sec. 7.2.1). Memory: optimizer states
drop from ``K*Psi`` to ``K*Psi/N`` bytes.

Design choice, as in DeepSpeed and FSDP: all parameters (and gradients) are
re-homed into one flat, padded buffer, so a rank's shard is a contiguous
*view*. The optimizer updates that view in place; nothing is copied besides
the collective's send buffer.

This is an educational reference, not a production optimizer: no bucketing,
no overlap of communication with backward, no mixed precision.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn


class Zero1Optimizer:
    """Shard any elementwise ``torch.optim`` optimizer's state across a process group.

    Elementwise optimizers (SGD, Adam, AdamW, ...) produce bit-for-bit the same
    update on a shard as on the full tensor, which is what makes ZeRO-1 exact.
    Optimizers that couple elements across a tensor (LAMB's trust ratio,
    Shampoo, Adafactor's factored moments) are *not* safe to shard this way.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        optimizer_cls: type[torch.optim.Optimizer] = torch.optim.AdamW,
        *,
        process_group: dist.ProcessGroup | None = None,
        max_grad_norm: float | None = None,
        **optimizer_kwargs: Any,
    ) -> None:
        self.params = [p for p in dict.fromkeys(params) if p.requires_grad]
        if not self.params:
            raise ValueError("no trainable parameters")
        self.group = process_group
        self.world = dist.get_world_size(process_group) if dist.is_initialized() else 1
        self.rank = dist.get_rank(process_group) if dist.is_initialized() else 0
        self.max_grad_norm = max_grad_norm

        dtype, device = self.params[0].dtype, self.params[0].device
        total = sum(p.numel() for p in self.params)
        self.shard_numel = math.ceil(total / self.world)
        padded = self.shard_numel * self.world
        self.numel, self.padded_numel = total, padded

        # Re-home parameters and gradients into flat buffers; p.data / p.grad become views.
        self.flat_param = torch.zeros(padded, dtype=dtype, device=device)
        self.flat_grad = torch.zeros(padded, dtype=dtype, device=device)
        offset = 0
        with torch.no_grad():
            for p in self.params:
                n = p.numel()
                self.flat_param[offset:offset + n].copy_(p.reshape(-1))
                p.data = self.flat_param[offset:offset + n].view_as(p)
                # Autograd accumulates in place into an existing .grad, so the
                # view stays valid across steps as long as we zero it in place.
                p.grad = self.flat_grad[offset:offset + n].view_as(p)
                offset += n

        lo = self.rank * self.shard_numel
        # A Parameter that shares storage with this rank's slice of flat_param.
        self.shard = nn.Parameter(self.flat_param[lo:lo + self.shard_numel])
        self.optimizer = optimizer_cls([self.shard], **optimizer_kwargs)

    # -- training-loop API -------------------------------------------------
    def zero_grad(self) -> None:
        self.flat_grad.zero_()

    @torch.no_grad()
    def step(self) -> Tensor | None:
        """Reduce-scatter grads, update the local shard, all-gather params.

        Returns the global (pre-clipping) gradient norm when clipping is enabled.
        """
        grad_shard = torch.empty_like(self.shard)
        if self.world > 1:
            dist.reduce_scatter_tensor(grad_shard, self.flat_grad, group=self.group)
            grad_shard.div_(self.world)
        else:
            grad_shard.copy_(self.flat_grad)

        norm: Tensor | None = None
        if self.max_grad_norm is not None:
            sq = grad_shard.float().pow(2).sum()
            if self.world > 1:
                dist.all_reduce(sq, group=self.group)
            norm = sq.sqrt()
            # Same rule as torch.nn.utils.clip_grad_norm_.
            coef = torch.clamp(self.max_grad_norm / (norm + 1e-6), max=1.0)
            grad_shard.mul_(coef.to(grad_shard.dtype))

        self.shard.grad = grad_shard
        self.optimizer.step()
        self.shard.grad = None  # free the gradient shard

        if self.world > 1:
            dist.all_gather_into_tensor(self.flat_param, self.shard.detach().clone(),
                                        group=self.group)
        return norm

    # -- introspection -----------------------------------------------------
    def state_bytes(self) -> int:
        return sum(
            v.numel() * v.element_size()
            for s in self.optimizer.state.values()
            for v in s.values()
            if isinstance(v, Tensor)
        )
