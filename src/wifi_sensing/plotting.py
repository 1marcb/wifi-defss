"""Small plotting helpers so every figure in results/ looks the same."""

from __future__ import annotations

import matplotlib.pyplot as plt

from .paths import figure_path

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)


def save(fig, block: str, name: str, close: bool = True):
    """Save `fig` to results/figures/<block>/<name>.png and return the path."""
    path = figure_path(block, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if close:
        plt.close(fig)
    return path


def db(x, floor: float = 1e-12):
    import numpy as np

    return 10 * np.log10(np.maximum(np.asarray(x, dtype=float), floor))
