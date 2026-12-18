"""Method 3 -- the CSI ratio (FarSense, Section 8.5).

    q[k, t] = H_1 / H_2 = (S_1 + a_1 z) / (S_2 + a_2 z),  z = exp(-j 2 pi d(t) / lambda)   (8.10)

A Moebius transformation of z (8.11): arcs map to arcs, and depending on S_1, S_2
a small arc can map to a much longer one -- the source of the ratio's extra
sensitivity. Shared impairments cancel exactly; common-mode amplitude noise mostly does.

Note: Widar2.0 used conjugate multiplication, not the ratio. The ratio is FarSense's.
"""

from __future__ import annotations

import numpy as np


def sanitize_ratio(H: np.ndarray, num: int = 0, den: int = 1, eps: float = 1e-12) -> np.ndarray:
    """Textbook Listing 8.1. H: (T, K, M) -> (T, K).

    Near-zero denominators (nulled DC subcarrier, deep fades) are clamped to eps
    instead of producing infinities.
    """
    d = H[:, :, den]
    d = np.where(np.abs(d) < eps, eps, d)
    return H[:, :, num] / d
