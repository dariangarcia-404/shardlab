"""Draw docs/zero_stages.svg: what each ZeRO stage / FSDP strategy keeps on each GPU.

Bar heights are to scale for mixed-precision AdamW (2 + 2 + 12 bytes/param)
with N = 4 data-parallel ranks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

N = 4
# (label, bytes/param) for one replica; order is bottom to top.
PARTS = [("params (bf16)", 2.0, "#4C72B0"), ("grads (bf16)", 2.0, "#DD8452"),
         ("optimizer: fp32 master + Adam m, v", 12.0, "#55A868")]
ROWS = [
    ("DDP", "16Ψ", set()),
    ("ZeRO-1\n(optimizer states)", "4Ψ + 12Ψ/N", {2}),
    ("ZeRO-2 ≈ FSDP SHARD_GRAD_OP\n(+ gradients)", "2Ψ + 14Ψ/N", {1, 2}),
    ("ZeRO-3 ≈ FSDP FULL_SHARD\n(+ parameters)", "16Ψ/N", {0, 1, 2}),
]


def main(out: Path) -> None:
    fig, axes = plt.subplots(1, len(ROWS), figsize=(13, 4.2), sharey=True)
    for ax, (title, formula, sharded) in zip(axes, ROWS, strict=True):
        for gpu in range(N):
            y = 0.0
            for i, (_, size, color) in enumerate(PARTS):
                if i in sharded:
                    # The full-size slot, faint, with this rank's 1/N slice solid.
                    ax.add_patch(Rectangle((gpu, y), 0.8, size, facecolor=color, alpha=0.12,
                                           edgecolor=color, lw=0.5, ls=":"))
                    ax.add_patch(Rectangle((gpu, y + gpu * size / N), 0.8, size / N,
                                           facecolor=color, edgecolor="white", lw=0.5))
                else:
                    ax.add_patch(Rectangle((gpu, y), 0.8, size, facecolor=color,
                                           edgecolor="white", lw=0.5))
                y += size
        ax.set_xlim(-0.2, N)
        ax.set_ylim(0, 18)
        ax.set_xticks([g + 0.4 for g in range(N)], [f"GPU{g}" for g in range(N)], fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.text(N / 2 - 0.1, 16.8, f"per GPU: {formula}", ha="center", fontsize=10,
                fontweight="bold")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("bytes per parameter (one replica = 16)")
    handles = [Patch(color=c, label=lbl) for lbl, _, c in PARTS]
    handles.append(Patch(facecolor="grey", alpha=0.15, label="sharded away (lives on another GPU)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent.parent / "docs" / "zero_stages.svg")
