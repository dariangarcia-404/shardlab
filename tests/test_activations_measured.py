"""The activation formula must equal what autograd actually saves, byte for byte."""

import pytest
import torch

from shardlab.configs import TransformerConfig
from shardlab.model import PRECISIONS, Strategy, Workload, activation_memory
from shardlab.nn.gpt import GPT
from shardlab.validation.measure import SavedTensorTracker

CASES = [
    # arch, n_kv_heads, attention impl, checkpointing, dropout
    ("gpt2", None, "eager", False, 0.0),
    ("gpt2", None, "sdpa", False, 0.0),
    ("gpt2", None, "eager", True, 0.0),
    ("gpt2", None, "eager", False, 0.1),
    ("llama", None, "eager", False, 0.0),
    ("llama", 2, "eager", False, 0.0),
    ("llama", 2, "sdpa", False, 0.0),
    ("llama", None, "sdpa", True, 0.0),
]


@pytest.mark.parametrize("arch,kv,impl,ckpt,dropout", CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_saved_tensors_equal_formula(arch: str, kv: int | None, impl: str, ckpt: bool,
                                     dropout: float, dtype: torch.dtype) -> None:
    b, s = 2, 24
    cfg = TransformerConfig("t", arch, 2, 64, 4, 97, 160 if arch == "llama" else 256,  # type: ignore[arg-type]
                            n_kv_heads=kv, max_seq_len=s)
    torch.manual_seed(0)
    model = GPT(cfg, attn_impl=impl, dropout=dropout, activation_checkpointing=ckpt).to(dtype)  # type: ignore[arg-type]
    model.train()
    idx = torch.randint(0, cfg.vocab_size, (b, s))
    tgt = torch.randint(0, cfg.vocab_size, (b, s))
    tracker = SavedTensorTracker(model)
    with tracker.track():
        loss = model(idx, tgt)
    loss.backward()  # the graph must still be valid
    prec = PRECISIONS["fp32" if dtype == torch.float32 else "bf16-mixed"]
    w = Workload(micro_batch=b, seq_len=s, attention="flash" if impl == "sdpa" else "eager",
                 dropout=dropout > 0, dropout_mask_bytes=prec.activation_bytes)  # CPU path
    predicted = activation_memory(cfg, w, prec, Strategy(activation_checkpointing=ckpt)).stored
    if arch == "gpt2" and dtype == torch.bfloat16:
        # The model assumes CUDA's LayerNorm, which keeps mean/rstd in fp32; the CPU
        # kernel keeps them in the input dtype (2 bytes instead of 4).
        norms = 1 + (0 if ckpt else 2 * cfg.n_layers)
        predicted -= norms * 2 * s * b * (4 - 2)
    # +4 bytes: the scalar `total_weight` that nll_loss saves.
    assert tracker.total_bytes == predicted + 4, tracker.shapes
