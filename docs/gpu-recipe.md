# Running the validation on a multi-GPU machine

The validation scripts are backend-agnostic: the same `torchrun` jobs that run
on CPU with gloo run on CUDA with NCCL via `--backend nccl`. No GPU numbers are
published in this repository yet; this page is the recipe for producing them,
and [`results-template.md`](results-template.md) is the format to report them in.

## 1. Machine

Any single node with 2–8 NVIDIA GPUs works (rented by the hour from a cloud or
GPU marketplace is fine). Prefer an NVLink/NVSwitch box (e.g. 8×A100/H100 SXM)
if you also want to compare the communication model; PCIe boxes validate
memory just as well. A recent driver and a CUDA build of PyTorch ≥ 2.6 are
the only requirements.

## 2. Setup

```bash
git clone <this repo> shardlab && cd shardlab
python -m venv .venv && . .venv/bin/activate
pip install torch            # the default wheel on Linux is a CUDA build
pip install -e ".[dev]"
pytest -q                    # CPU tests, ~1 min; sanity check of the install

RUN=results/gpu-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '-')
mkdir -p $RUN
nvidia-smi > $RUN/nvidia-smi.txt
nvidia-smi topo -m > $RUN/topology.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version())" > $RUN/versions.txt
```

## 3. Memory accounting + numerical equivalence (same matrix as CPU)

```bash
python -m shardlab.validation.suite --backend nccl --max-world 8 --out $RUN/raw
python -m shardlab.validation.report --raw $RUN/raw --out $RUN
```

On CUDA the training script additionally records
`torch.cuda.max_memory_allocated()` per rank, and the report adds a column
comparing it with the model's (deliberately conservative) peak estimate. Note
that on CUDA, bf16 LayerNorm statistics are fp32 and dropout masks are 1 byte,
which is what the model assumes by default.

## 4. A larger model, so the bytes are not dominated by tiny tensors

Extra arguments are passed through to every training job:

```bash
python -m shardlab.validation.suite --backend nccl --max-world 8 --out $RUN/raw-large \
    --layers 24 --hidden 2048 --heads 16 --vocab 32000 --seq-len 2048 --micro-batch 4 --steps 30
python -m shardlab.validation.report --raw $RUN/raw-large --out $RUN/large
```

## 5. Throughput (optional, separate from validation)

The step times in the JSON files are real wall-clock times. To compare them
with `shardlab plan`'s estimate, run the planner with the measured
configuration and your GPU preset, and report both side by side, together
with the `compute_efficiency` / `link_efficiency` that would make them agree.
That calibrates the two efficiency knobs for your hardware; it does not
validate them.

## What to commit

`$RUN/validation.md`, `$RUN/validation.json`, `$RUN/loss_curves.png`, the raw
JSON files, and the three `.txt` files from step 2. Fill in
`docs/results-template.md` as `$RUN/README.md`.
