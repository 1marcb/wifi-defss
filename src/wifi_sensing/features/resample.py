"""Step 1.19 -- uniform resampling from irregular timestamps (Section 9.1).

ALWAYS resample before any frequency-domain operation. Every filter and STFT
assumes uniform sampling; CSI packets never arrive uniformly.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d


def resample_uniform(csi: np.ndarray, timestamps: np.ndarray, fs_target: float):
    """Textbook Listing 9.1. csi: (T, ...) complex; timestamps: (T,) s, increasing.

    Returns (csi_uniform (T2, ...), t_uniform (T2,)). Real and imaginary parts are
    interpolated separately (linear), which is correct for complex data.
    """
    timestamps = np.asarray(timestamps, float)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must be strictly increasing (sort and de-duplicate first)")
    t_new = np.arange(timestamps[0], timestamps[-1], 1.0 / fs_target)
    f_re = interp1d(timestamps, np.real(csi), axis=0, kind="linear")
    if np.iscomplexobj(csi):
        f_im = interp1d(timestamps, np.imag(csi), axis=0, kind="linear")
        return f_re(t_new) + 1j * f_im(t_new), t_new
    return f_re(t_new), t_new


def interpacket_intervals(timestamps: np.ndarray) -> np.ndarray:
    """Step 1.26 -- the intervals whose histogram proves resampling is necessary."""
    return np.diff(np.asarray(timestamps, float))
