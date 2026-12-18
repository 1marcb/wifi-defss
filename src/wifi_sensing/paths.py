"""Where things live on disk.

Datasets are large and must not sit inside OneDrive or the git repo, so the data
directory defaults to %USERPROFILE%/wifi-csi-data and can be overridden with the
WIFI_CSI_DATA environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"


def data_dir() -> Path:
    """Root folder for downloaded datasets and captures."""
    env = os.environ.get("WIFI_CSI_DATA")
    return Path(env) if env else Path.home() / "wifi-csi-data"


def display_path(p) -> str:
    """Path for reports and notebooks: the home folder shown as '~' so results never embed
    a personal absolute path (this repository is public)."""
    s, home = str(p), str(Path.home())
    return "~" + s[len(home):] if s.lower().startswith(home.lower()) else s


def figure_path(block: str, name: str) -> Path:
    """results/figures/<block>/<name>.png, creating the folder if needed."""
    out = FIGURES_DIR / block
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{name}.png"


def table_path(name: str, suffix: str = ".md") -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    return TABLES_DIR / f"{name}{suffix}"
