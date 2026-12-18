"""Shared helpers for the experiment scripts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wifi_sensing.paths import display_path, table_path
from wifi_sensing.plotting import save  # noqa: F401  (re-exported for the block modules)


def _jsonable(v):
    if isinstance(v, str):
        return display_path(v) if Path(v).is_absolute() else v
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def write_metrics(block: str, metrics: dict, markdown: str = "") -> None:
    """results/tables/<block>.json (machine-readable) and .md (for humans)."""
    # Explicit UTF-8: Windows' default text encoding (cp1252) mangles characters like ±.
    table_path(block, ".json").write_text(json.dumps(_jsonable(metrics), indent=2), encoding="utf-8")
    if markdown:
        table_path(block, ".md").write_text(markdown.strip() + "\n", encoding="utf-8")


def banner(text: str) -> None:
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")
