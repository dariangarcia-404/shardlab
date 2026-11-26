import pytest
import torch

from shardlab.configs import MODELS, TransformerConfig
from shardlab.model import count_params
from shardlab.nn.gpt import GPT

# Published parameter counts of the reference models.
PUBLISHED = {
    "gpt2-small": 124_439_808,
    "gpt2-medium": 354_823_168,
    "gpt2-large": 774_030_080,
    "gpt2-xl": 1_557_611_200,
    "llama-7b": 6_738_415_616,
    "llama-13b": 13_015_864_320,
    "llama-70b": 68_976_648_192,
    "llama3-8b": 8_030_261_248,
}


@pytest.mark.parametrize("name", sorted(PUBLISHED))
def test_preset_param_counts(name: str) -> None:
    assert count_params(MODELS[name]).total == PUBLISHED[name]


SMALL = [
    TransformerConfig("g", "gpt2", 2, 64, 4, 101, 256, max_seq_len=16),
    TransformerConfig("g-untied", "gpt2", 2, 64, 4, 101, 256, max_seq_len=16,
                      tie_embeddings=False),
    TransformerConfig("l", "llama", 3, 64, 4, 101, 160, max_seq_len=16),
    TransformerConfig("l-gqa", "llama", 2, 64, 8, 101, 160, n_kv_heads=2, max_seq_len=16),
]


@pytest.mark.parametrize("cfg", SMALL, ids=lambda c: c.name)
def test_formula_matches_pytorch_module(cfg: TransformerConfig) -> None:
    model = GPT(cfg)
    pc = count_params(cfg)
    assert sum(p.numel() for p in model.parameters()) == pc.total
    blk = model.blocks[0]
    assert sum(p.numel() for p in blk.parameters()) == pc.per_layer


def test_tensor_parallel_split() -> None:
    cfg = MODELS["llama-7b"]
    full, tp8 = count_params(cfg), count_params(cfg, 8)
    # Only the norm weights are replicated in Llama.
    replicated = cfg.n_layers * 2 * cfg.hidden + cfg.hidden
    assert tp8.total * 8 == full.total + 7 * replicated
    with pytest.raises(ValueError):
        count_params(MODELS["llama-70b"], 16)  # 8 KV heads cannot be split 16 ways


def test_matmul_params_exclude_norms_and_biases() -> None:
    cfg = SMALL[0]
    model = GPT(cfg)
    blk = model.blocks[0]
    weights = sum(m.weight.numel() for m in blk.modules() if isinstance(m, torch.nn.Linear))
    assert count_params(cfg).per_layer_matmul == weights
