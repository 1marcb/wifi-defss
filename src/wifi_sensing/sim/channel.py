"""Step 1.3 -- multipath channel as a tapped delay line, plus AWGN.

Equation (6.2):  h(t) = sum_l a_l delta(t - tau_l)
Equation (6.3):  H(f) = sum_l a_l exp(-j 2 pi f tau_l)      <- "the entire project"
"""

from __future__ import annotations

import numpy as np


def impulse_response(taps: dict[int, complex]) -> np.ndarray:
    """{delay_in_samples: complex_gain} -> h[n] of length max_delay + 1."""
    h = np.zeros(max(taps) + 1, dtype=complex)
    for d, a in taps.items():
        h[d] += a
    return h


def complex_awgn(shape, variance: float, rng: np.random.Generator) -> np.ndarray:
    """Circularly-symmetric complex Gaussian noise CN(0, variance)."""
    return np.sqrt(variance / 2) * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator, signal_power: float | None = None):
    """Add noise so that mean|x|^2 / noise_var = 10^(snr_db/10). Returns (y, noise_var)."""
    p = np.mean(np.abs(x) ** 2) if signal_power is None else signal_power
    var = p / 10 ** (snr_db / 10)
    return x + complex_awgn(x.shape, var, rng), var


def multipath_channel(x: np.ndarray, taps: dict[int, complex], snr_db: float, rng: np.random.Generator):
    """Textbook Listing 6.1: linear convolution with h, truncated to len(x), plus AWGN.

    Returns (y, h).
    """
    h = impulse_response(taps)
    y = np.convolve(x, h)[: len(x)]
    y, _ = add_awgn(y, snr_db, rng)
    return y, h


def cfr_from_paths(freqs_hz: np.ndarray, gains: np.ndarray, delays_s: np.ndarray) -> np.ndarray:
    """Equation (6.3) evaluated at arbitrary frequencies, for continuous delays.

    freqs_hz: (K,), gains/delays: (L,)  ->  H: (K,)
    """
    f = np.asarray(freqs_hz)[:, None]
    return np.sum(np.asarray(gains)[None, :] * np.exp(-2j * np.pi * f * np.asarray(delays_s)[None, :]), axis=1)
