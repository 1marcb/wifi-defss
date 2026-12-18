"""Widar3.0 (Zheng et al., 2019) -- the cross-domain gold standard (Section 10.1.2).

One transmitter, six Intel 5300 receivers, 5.8 GHz, 30 subcarriers. Ships three
representations: raw CSI (.dat), Doppler profiles (DFS) and body-coordinate
velocity profiles (BVP). Download from IEEE DataPort (free account, CC BY 4.0;
DOI 10.21227/7znf-qp86) or the Tsinghua/Baidu mirrors listed on the project page,
into <data_dir>/widar3/. See docs/datasets.md.

From the dataset README (README.pdf on the Tsinghua mirror):
    CSI  id-a-b-c-d-rX.dat  a = gesture, b = torso location, c = face orientation,
                            d = repetition, X = receiver 1..6
    DFS  id-a-b-c-d*.mat    6 x 121 x T, bins [-60, 60] Hz, 1000 Hz time sampling
    BVP  id-a-b-c-d*.mat    20 x 20 x T, velocity x/y in [-2, 2] m/s, 10 Hz
Precomputed DFS is NOT on the Tsinghua mirror ("accessed from our FTP").

GESTURE IDS DEPEND ON THE DATE FOLDER -- use `gesture_name(date, user, id)`.
DFS FREQUENCY ORDER: get_doppler_spectrum.m stores bins as [0..60, -60..-1],
not ascending; `load_widar_dfs` re-sorts them.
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
WIDAR_FC = 5.825e9                     # channel 165 (20 MHz)
DFS_FREQS = np.arange(-60, 61, dtype=float)                                  # ascending, as returned
DFS_FREQS_FILE_ORDER = np.r_[0:61, -60:0].astype(float)                      # as stored by the MATLAB
GESTURES = ["Push&Pull", "Sweep", "Clap", "Slide", "Draw-O (circle)", "Draw-Zigzag"]

_G6V = ["Push&Pull", "Sweep", "Clap", "Draw-O(V)", "Draw-Zigzag(V)", "Draw-N(V)"]
_G6H = ["Push&Pull", "Sweep", "Clap", "Draw-O(H)", "Draw-Zigzag(H)", "Draw-N(H)"]
_G9 = ["Push&Pull", "Sweep", "Clap", "Slide", "Draw-O(H)", "Draw-Zigzag(H)", "Draw-N(H)", "Draw-Triangle(H)",
       "Draw-Rectangle(H)"]
_SHAPES = ["Slide", "Draw-O(H)", "Draw-Zigzag(H)", "Draw-N(H)", "Draw-Triangle(H)", "Draw-Rectangle(H)"]
_DIGITS = [f"Draw-{d}" for d in range(1, 10)] + ["Draw-0"]
# README table: date -> (room, gesture list in ID order 1..n); per-user lists where the README splits them.
WIDAR_DATES = {
    "20181109": (1, ["Push&Pull", "Sweep", "Clap", "Slide", "Draw-Zigzag(V)", "Draw-N(V)"]),
    "20181112": (1, _DIGITS), "20181116": (1, _DIGITS),
    "20181115": (1, _G6V), "20181117": (2, _G6V), "20181118": (2, _G6V),
    "20181121": (1, _SHAPES), "20181127": (2, _SHAPES), "20181128": (2, _G6H),
    "20181130": (1, _G9), "20181204": (2, _G9),
    "20181205": (2, {"user2": _SHAPES[1:], "user3": _SHAPES}),
    "20181208": (2, {"user2": _G9[:4], "user3": _G9[:3]}),
    "20181209": (2, {"user2": _G9[:1], "user6": _G9[:6]}),
    "20181211": (3, _G9[:6]),
}
TORSO_LOCATIONS_M = {1: (1.365, 0.455), 2: (0.455, 0.455), 3: (0.455, 1.365), 4: (1.365, 1.365), 5: (0.91, 0.91),
                     6: (2.275, 1.365), 7: (2.275, 2.275), 8: (1.365, 2.275)}
FACE_ORIENTATIONS_DEG = {1: -90, 2: -45, 3: 0, 4: 45, 5: 90}          # 0 = facing the TX at (0, 0)


def gesture_name(date: str, user: str, gesture_id: int) -> str:
    """Map a filename gesture ID to its name for a given collection date (IDs differ by date)."""
    _, table = WIDAR_DATES[date[:8]]
    names = table[user] if isinstance(table, dict) else table
    return names[(gesture_id - 1) % len(names)]          # digit dates use ID 0 for "Draw-0"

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


def find_widar_files(kind: str = "dat", root=None, date: str | None = None) -> list[Path]:
    """Dataset files under the Widar folder (the reference-code sample data is excluded)."""
    root = Path(root) if root else widar_dir()
    out = []
    for p in root.rglob(f"*.{kind}"):
        if not _NAME.match(p.name) or "DFSExtractionCode" in p.parts or "_downloads" in p.parts:
            continue
        if date and date not in p.parts:
            continue
        out.append(p)
    return sorted(out)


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


def load_widar_dfs(path, file_order: str = "matlab"):
    """DFS profile -> (dfs (6, 121, T) with ascending frequency, freqs (121,) Hz).

    file_order="matlab" assumes the order get_doppler_spectrum.m writes, [0..60, -60..-1],
    and re-sorts it; pass "ascending" if a file turns out to be stored sorted.
    """
    dfs = _single_3d_array(path)
    if dfs.shape[1] != DFS_FREQS.size and dfs.shape[0] == DFS_FREQS.size:
        dfs = np.transpose(dfs, (1, 0, 2))
    if file_order == "matlab":
        dfs = dfs[:, np.argsort(DFS_FREQS_FILE_ORDER), :]
    return dfs, DFS_FREQS


def load_widar_bvp(path) -> np.ndarray:
    """BVP -> (20, 20, T): velocity components along x and y in body coordinates."""
    return _single_3d_array(path)
