"""Step 1.35 -- the steering vector (Section 12.1).

A plane wave from angle theta (from broadside) reaches element m after an extra
path m d sin(theta), i.e. a phase lag 2 pi m d sin(theta) / lambda:

    a(theta) = [1, e^{-j 2 pi d sin(theta)/lambda}, ..., e^{-j 2 pi (M-1) d sin(theta)/lambda}]^T   (12.1)

Why d = lambda/2 (12.2): the inter-element phase step 2 pi d sin(theta)/lambda must
stay within (-pi, pi] for every theta in [-90, 90] deg, i.e. d <= lambda/2.
Larger spacing aliases; smaller wastes aperture.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def steering_vector(theta: float, M: int, d_over_lambda: float = 0.5) -> np.ndarray:
    """Textbook Listing 12.1. theta in radians from broadside. Returns (M,)."""
    m = np.arange(M)
    return np.exp(-2j * np.pi * d_over_lambda * m * np.sin(theta))


def steering_matrix(thetas: np.ndarray, M: int, d_over_lambda: float = 0.5) -> np.ndarray:
    """Columns are steering vectors: (M, len(thetas)). thetas in radians."""
    m = np.arange(M)[:, None]
    return np.exp(-2j * np.pi * d_over_lambda * m * np.sin(np.asarray(thetas))[None, :])


def array_factor(theta: np.ndarray, M: int, d_over_lambda: float = 0.5, steer: float = 0.0) -> np.ndarray:
    """Normalised |a(steer)^H a(theta)| / M for a uniform array (conventional beam pattern)."""
    a0 = steering_vector(steer, M, d_over_lambda)
    A = steering_matrix(np.atleast_1d(theta), M, d_over_lambda)
    return np.abs(a0.conj() @ A) / M


def half_power_beamwidth_deg(M: int, d_over_lambda: float = 0.5) -> float:
    """Full -3 dB beamwidth at broadside, solved exactly. M=3, d=lambda/2 -> 36.2 deg (Section 12.7)."""
    f = lambda th: array_factor(th, M, d_over_lambda)[0] ** 2 - 0.5  # noqa: E731
    th = brentq(f, 1e-6, np.pi / 2 - 1e-6)
    return float(np.rad2deg(2 * th))
