"""Step 1.20 -- the Hampel outlier filter (Section 9.2).

    if |x_i - m_i| > n_sigma * 1.4826 * MAD_i  then  x_i <- m_i          (9.1)

1.4826 = 1 / Phi^{-1}(0.75) turns a median absolute deviation into a
Gaussian-equivalent standard deviation. The filter is CONDITIONAL: normal
samples are untouched, only outliers are replaced, so it removes bursts
without smearing the signal.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MAD_SCALE = 1.4826


def hampel(x: np.ndarray, window: int = 11, n_sigma: float = 3.0):
    """Hampel filter along axis 0 (time), vectorised over all other axes.

    Exact rolling MAD: for each sample i, m_i = median of the window centred on i
    and MAD_i = median(|x_j - m_i|) over that SAME window. (Listing 9.2 uses a
    cheaper approximation, median_filter(|x - m|), which centres each |x_j - m_j|
    on its own median.) Edges use 'nearest' padding. Real input only; filter the
    real and imaginary parts (or amplitude and phase) separately.

    False alarms depend on the window: with only `window` samples the MAD is a
    noisy sigma estimate, so on pure Gaussian noise n_sigma=3 flags ~6.8 % of
    samples at window 5, ~2.8 % at 11 and ~1.0 % at 31 (vs 0.27 % with a perfect
    sigma). The damage is small -- a flagged sample is replaced by a nearby median.

    Returns (filtered, outlier_mask).
    """
    x = np.asarray(x, float)
    if window % 2 == 0:
        raise ValueError("window must be odd")
    h = window // 2
    pad = [(h, h)] + [(0, 0)] * (x.ndim - 1)
    xp = np.pad(x, pad, mode="edge")
    win = sliding_window_view(xp, window, axis=0)              # (T, ..., window)
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[..., None]), axis=-1)
    outliers = np.abs(x - med) > n_sigma * MAD_SCALE * mad
    out = np.where(outliers, med, x)
    return out, outliers


def hampel_complex(z: np.ndarray, window: int = 11, n_sigma: float = 3.0):
    """Apply the Hampel filter to real and imaginary parts independently."""
    re, m1 = hampel(np.real(z), window, n_sigma)
    im, m2 = hampel(np.imag(z), window, n_sigma)
    return re + 1j * im, m1 | m2
