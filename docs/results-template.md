# GPU validation results: `<GPU model> × <count>`

> Template. Copy to `results/gpu-<name>/README.md` and replace every `<...>`.
> Only report numbers produced by `shardlab.validation` on that machine.

## Environment

| | |
|---|---|
| GPUs | `<count> × <model>, <memory> GB` |
| interconnect | `<NVLink/NVSwitch/PCIe; paste nvidia-smi topo -m summary>` |
| driver / CUDA / NCCL | `<versions.txt>` |
| PyTorch | `<version>` |
| shardlab commit | `<git rev-parse --short HEAD>` |
| date | `<YYYY-MM-DD>` |

## Commands

```bash
python -m shardlab.validation.suite --backend nccl --max-world <N> --out <RUN>/raw
python -m shardlab.validation.report --raw <RUN>/raw --out <RUN>
```

## Memory: measured vs. model

`<paste the first table of validation.md>`

| run | ranks | `max_memory_allocated` (MiB) | model peak (MiB) | ratio |
|---|---|---|---|---|
| `<...>` | | | | |

## Numerical equivalence

`<paste the second table of validation.md>`

## Throughput (optional)

| run | measured s/step | `shardlab plan` estimate (lo–hi) | efficiencies used |
|---|---|---|---|
| `<...>` | | | |

## Notes / deviations

`<anything that did not match, and why>`
