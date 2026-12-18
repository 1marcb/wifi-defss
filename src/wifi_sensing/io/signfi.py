"""SignFi (Ma et al., 2018) -- the best first real dataset (Section 10.1.1).

276 sign gestures, Intel 5300, 30 subcarriers x 3 antennas, 200 packets per
instance. Files are distributed under the authors' Terms of Use (non-commercial
research/education only, no redistribution): download them yourself from
https://github.com/yongsen/SignFi and place them in <data_dir>/signfi/.

    dataset_lab_276_dl.mat  1.44 GB  csid_lab (200, 30, 3, 5520), label_lab   one user
    dataset_lab_276_ul.mat  1.33 GB  uplink, 276 words, lab
    dataset_home_276.mat    1.37 GB  downlink + uplink, 276 words, home, 2760 instances
    dataset_lab_150.mat     1.93 GB  150 words, lab, 7500 instances, FIVE users

Only `csid_lab`/`label_lab` are named in the README; the loader therefore
discovers variables by shape instead of trusting names.
SignFi ships no per-packet timestamps; the nominal interval is 5 ms (200 Hz).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..paths import data_dir
from .matfile import list_variables, load_variables

SIGNFI_FILES = {
    "lab_276_dl": "dataset_lab_276_dl.mat",
    "lab_276_ul": "dataset_lab_276_ul.mat",
    "home_276": "dataset_home_276.mat",
    "lab_150": "dataset_lab_150.mat",
}
SIGNFI_FS = 200.0          # nominal packets per second (5 ms interval)


@dataclass
class SignFiData:
    csi: np.ndarray            # (N, T=200, K=30, M=3) complex
    labels: np.ndarray         # (N,)
    csi_var: str
    label_var: str | None
    source: str
    fs: float = SIGNFI_FS


def signfi_path(name: str = "lab_276_dl") -> Path:
    return data_dir() / "signfi" / SIGNFI_FILES[name]


def _csi_candidates(variables: dict) -> list[str]:
    out = []
    for name, (shape, dtype) in variables.items():
        if len(shape) == 4 and 30 in shape and 3 in shape:
            out.append(name)
    # prefer raw downlink CSI ("csid...") when several are present
    return sorted(out, key=lambda n: (not n.lower().startswith("csid"), n))


def to_canonical(arr: np.ndarray) -> np.ndarray:
    """MATLAB (packets, subcarriers, antennas, instances) -> (instances, T, K, M).

    Axes are identified by size (200 packets, 30 subcarriers, 3 antennas) so a
    differently ordered file is still read correctly.
    """
    shape = list(arr.shape)
    try:
        ax_k = shape.index(30)
        ax_m = next(i for i, s in enumerate(shape) if s == 3 and i != ax_k)
        ax_t = next(i for i, s in enumerate(shape) if s == 200 and i not in (ax_k, ax_m))
        ax_n = ({0, 1, 2, 3} - {ax_k, ax_m, ax_t}).pop()
    except (ValueError, StopIteration, KeyError):
        ax_t, ax_k, ax_m, ax_n = 0, 1, 2, 3               # book's documented order
    return np.transpose(arr, (ax_n, ax_t, ax_k, ax_m))


def _cache_paths(path: Path):
    return path.with_suffix(".csi.npy"), path.with_suffix(".labels.npy"), path.with_suffix(".meta.json")


def load_signfi(path=None, csi_var: str | None = None, label_var: str | None = None, cache: bool = True) -> SignFiData:
    """Load one SignFi .mat file into the canonical layout. Path defaults to lab_276_dl.

    The first load decompresses the .mat (peak ~3 GB RAM for lab_276_dl) and, with
    cache=True, writes the canonical complex64 array next to it as <name>.csi.npy.
    Later loads memory-map that file: near-zero RAM, and d.csi[i] reads one
    instance from disk on demand (instances are the first, contiguous axis).
    """
    path = Path(path) if path else signfi_path("lab_276_dl")
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download SignFi (see docs/datasets.md) and place the .mat files in "
            f"{data_dir() / 'signfi'}")
    c_csi, c_lab, c_meta = _cache_paths(path)
    if (cache and csi_var is None and label_var is None and c_csi.exists() and c_meta.exists()
            and c_csi.stat().st_mtime >= path.stat().st_mtime):
        meta = json.loads(c_meta.read_text())
        return SignFiData(np.load(c_csi, mmap_mode="r"), np.load(c_lab, allow_pickle=False),
                          meta["csi_var"], meta["label_var"], str(path))
    data = _load_signfi_mat(path, csi_var, label_var)
    if cache:
        np.save(c_csi, data.csi)
        np.save(c_lab, data.labels, allow_pickle=False)
        c_meta.write_text(json.dumps(dict(csi_var=data.csi_var, label_var=data.label_var)))
    return data


def _load_signfi_mat(path: Path, csi_var: str | None, label_var: str | None) -> SignFiData:
    variables = list_variables(path)
    if csi_var is None:
        cands = _csi_candidates(variables)
        if not cands:
            raise ValueError(f"No (200, 30, 3, N) CSI array in {path.name}. Variables: {variables}")
        csi_var = cands[0]
    if label_var is None:
        labs = [n for n in variables if "label" in n.lower()]
        label_var = labs[0] if labs else None
    d = load_variables(path, [csi_var] + ([label_var] if label_var else []))
    raw = d.pop(csi_var)
    # complex64 in C order with instances first: one contiguous block per instance.
    csi = np.ascontiguousarray(to_canonical(raw), dtype=np.complex64)
    del raw
    labels = np.asarray(d[label_var]).ravel() if label_var else np.zeros(csi.shape[0], int)
    if labels.dtype == object:
        labels = np.array([str(np.asarray(v).ravel()[0]) for v in labels])
    return SignFiData(csi, labels, csi_var, label_var, str(path))
