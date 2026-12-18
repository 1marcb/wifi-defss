"""Read any MATLAB .mat file (v5/v7 via SciPy, v7.3 = HDF5 via h5py).

`.mat` version 7.3 files are HDF5: scipy.io.loadmat raises NotImplementedError on
them (Section 10.2, Appendix F.3). h5py reads them, but MATLAB is column-major,
so every array comes back with its axes REVERSED, and complex numbers are a
compound dtype with 'real' and 'imag' fields. Both are fixed here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def is_v73(path) -> bool:
    with open(path, "rb") as f:
        return f.read(128)[:19] == b"MATLAB 7.3 MAT-file" or _is_hdf5(path)


def _is_hdf5(path) -> bool:
    with open(path, "rb") as f:
        head = f.read(1024)
    return b"\x89HDF\r\n\x1a\n" in head


def list_variables(path) -> dict[str, tuple]:
    """{name: (shape in MATLAB order, dtype string)} without loading the data."""
    path = Path(path)
    if is_v73(path):
        import h5py

        out = {}
        with h5py.File(path, "r") as f:
            for k, ds in f.items():
                if isinstance(ds, h5py.Dataset):
                    out[k] = (tuple(reversed(ds.shape)), str(ds.dtype))
        return out
    from scipy.io import whosmat

    return {name: (tuple(shape), cls) for name, shape, cls in whosmat(path)}


def _h5_to_numpy(ds) -> np.ndarray:
    arr = ds[()]
    if arr.dtype.names and {"real", "imag"} <= set(arr.dtype.names):
        arr = arr["real"] + 1j * arr["imag"]
    return np.asarray(arr).T      # undo MATLAB column-major axis reversal


def load_variables(path, names: list[str] | None = None) -> dict[str, np.ndarray]:
    """Load the named variables (all if None) as NumPy arrays in MATLAB axis order."""
    path = Path(path)
    if is_v73(path):
        import h5py

        with h5py.File(path, "r") as f:
            keys = [k for k in f.keys() if not k.startswith("#")] if names is None else names
            return {k: _h5_to_numpy(f[k]) for k in keys if isinstance(f[k], h5py.Dataset)}
    from scipy.io import loadmat

    d = loadmat(path, variable_names=names)
    return {k: v for k, v in d.items() if not k.startswith("__")}
