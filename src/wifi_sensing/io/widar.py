"""Widar3.0 (Zheng et al., 2019) -- the cross-domain gold standard (Section 10.1.2).

One transmitter, six Intel 5300 receivers, 5.8 GHz, 30 subcarriers. Ships three
representations: raw CSI (.dat), Doppler profiles (DFS) and body-coordinate
velocity profiles (BVP). Download from IEEE DataPort (free account, CC BY 4.0;
DOI 10.21227/7znf-qp86) or the Tsinghua/Baidu mirrors listed on the project page,
into <data_dir>/widar3/. See docs/datasets.md.

From the project page:
    CSI  id-a-b-c-d-rX.dat   X = receiver 1..6
    DFS  id-a-b-c-d.mat      6 x 121 x T, bins spanning [-60, 60] Hz
    BVP  id-a-b-c-d.mat      20 x 20 x T  (velocity along x, along y)

CAUTION -- field meanings. Most Widar3.0 code reads a-b-c-d as
gesture-location-orientation-repetition; one fetched description of the page
words them differently. Check README_IEEE_DataPort.pdf before trusting the
mapping below, and note that gesture IDs are known to map to different gestures
in different collection-date folders.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..paths import data_dir
from .csi_reader import CSIRecording, load_csi
from .matfile import list_variables, load_variables

WIDAR_FS = 1000.0                      # packets per second in Widar3.0 captures
DFS_FREQS = np.arange(-60, 61, dtype=float)   # 121 bins, Hz
GESTURES = ["Push&Pull", "Sweep", "Clap", "Slide", "Draw-O (circle)", "Draw-Zigzag"]

_NAME = re.compile(
    r"^(?P<user>[A-Za-z]+\d*)-(?P<a>\d+)-(?P<b>\d+)-(?P<c>\d+)-(?P<d>\d+)(?:-r(?P<rx>\d+))?(?:-.*)?\.(?P<ext>dat|mat)$"
)


@dataclass
class WidarName:
    user: str
    gesture: int        # field a  (verify, see module docstring)
    location: int       # field b
    orientation: int    # field c
    repetition: int     # field d
    receiver: int | None
    ext: str


def parse_widar_filename(name: str) -> WidarName:
    m = _NAME.match(Path(name).name)
    if not m:
        raise ValueError(f"not a Widar3.0 file name: {name}")
    g = m.groupdict()
    return WidarName(g["user"], int(g["a"]), int(g["b"]), int(g["c"]), int(g["d"]),
                     int(g["rx"]) if g["rx"] else None, g["ext"])


def widar_dir() -> Path:
    return data_dir() / "widar3"


def find_widar_files(kind: str = "dat", root=None) -> list[Path]:
    root = Path(root) if root else widar_dir()
    return sorted(p for p in root.rglob(f"*.{kind}") if _NAME.match(p.name))


def load_widar_csi(path) -> CSIRecording:
    """Raw Intel 5300 capture -> (T, 30, 3) complex + timestamps, via CSIKit.

    Some Widar3.0 .dat files are empty (packet loss); the maintainers say skip them.
    """
    if Path(path).stat().st_size == 0:
        raise ValueError(f"{path} is empty (known Widar3.0 packet-loss file); skip it")
    rec = load_csi(path)
    rec.meta["widar"] = parse_widar_filename(path)
    return rec


def _single_3d_array(path) -> np.ndarray:
    variables = list_variables(path)
    names = [n for n, (shape, _) in variables.items() if len(shape) == 3]
    if len(names) != 1:
        raise ValueError(f"expected exactly one 3-D array in {path}, found {variables}")
    return np.asarray(load_variables(path, names)[names[0]], dtype=float)


def load_widar_dfs(path):
    """DFS profile -> (dfs (6, 121, T), freqs (121,) Hz)."""
    dfs = _single_3d_array(path)
    if dfs.shape[1] != DFS_FREQS.size and dfs.shape[0] == DFS_FREQS.size:
        dfs = np.transpose(dfs, (1, 0, 2))
    return dfs, DFS_FREQS


def load_widar_bvp(path) -> np.ndarray:
    """BVP -> (20, 20, T): velocity components along x and y in body coordinates."""
    return _single_3d_array(path)
