"""Step 1.23 -- the full conditioning chain as one function (Listing 9.5).

    resample -> Hampel -> static removal -> band-pass -> (decimate)

Order matters: filtering before resampling is a failure mode (Section 9.8).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import bandpass, decimate_to
from .hampel import hampel
from .resample import resample_uniform
from .static_removal import pca_remove_static


@dataclass
class ConditioningStages:
    """Every intermediate stage, for the Checkpoint D four-panel figure."""

    t: np.ndarray
    raw: np.ndarray            # |CSI| after resampling, (T, K)
    hampel: np.ndarray
    static_removed: np.ndarray
    bandpassed: np.ndarray
    outliers: np.ndarray
    singular_values: np.ndarray


def condition(csi, timestamps, fs_target: float, band: tuple[float, float], fs_out: float | None = None,
              hampel_window: int = 11, n_drop: int = 1, order: int = 4, return_stages: bool = False):
    """Textbook Listing 9.5 on amplitude. csi: (T, K) complex (one antenna or a ratio).

    Returns the conditioned amplitude (T2, K), or a ConditioningStages object.
    """
    csi_u, t = resample_uniform(csi, timestamps, fs_target)
    amp = np.abs(csi_u)
    amp_h, outliers = hampel(amp, window=hampel_window, n_sigma=3.0)
    amp_s, sv = pca_remove_static(amp_h, n_drop=n_drop, return_sv=True)
    amp_b = bandpass(amp_s, fs_target, band[0], band[1], order=order)
    out = amp_b
    if fs_out and fs_out < fs_target:
        out = decimate_to(amp_b, fs_target, fs_out)
    if return_stages:
        return ConditioningStages(t, amp, amp_h, amp_s, amp_b, outliers, sv)
    return out


def select_subcarriers(x: np.ndarray, frac: float = 0.3) -> np.ndarray:
    """Section 9.6 variance ranking: indices of the most motion-sensitive subcarriers."""
    v = np.var(x, axis=0)
    n = max(1, int(round(frac * v.size)))
    return np.argsort(v)[::-1][:n]
