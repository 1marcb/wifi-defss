"""Step 1.13 -- corrupt clean CSI the way real hardware does (Chapter 8).

Measured phase on subcarrier k (Equation 8.3):
    phi_hat[k] = phi[k] - 2 pi k delta / N + beta + Z
    delta : per-packet timing offset (STO + packet-detection delay + SFO), samples
    beta  : per-packet constant phase (PLL + residual CFO)

KEY FACT (Section 8.2): delta and beta are SHARED by all antennas on one card.
That is why `add_impairments` draws one (delta, beta) per packet and applies it
to every antenna -- and why conjugate multiplication / the CSI ratio cancel it.
"""

from __future__ import annotations

import numpy as np


def add_impairments(
    H: np.ndarray,
    rng: np.random.Generator,
    delta_std: float = 3.0,
    N: int = 64,
    cfo_drift: float = 0.02,
    subcarrier_idx: np.ndarray | None = None,
    return_params: bool = False,
):
    """Textbook Listing 8.1. H: (T, K) or (T, K, M) clean CSI.

    subcarrier_idx: signed subcarrier indices k for the K columns
                    (default: k = arange(K) - K//2, as in the book).
    """
    T, K = H.shape[0], H.shape[1]
    k = np.arange(K) - K // 2 if subcarrier_idx is None else np.asarray(subcarrier_idx)

    delta = rng.normal(0, delta_std, T)                 # per-packet STO
    beta = rng.uniform(0, 2 * np.pi, T)                 # per-packet PLL phase
    beta = beta + np.cumsum(rng.normal(0, cfo_drift, T))  # slow CFO drift

    ramp = -2 * np.pi * np.outer(delta, k) / N          # (T, K)
    err = np.exp(1j * (ramp + beta[:, None]))
    out = H * (err[..., None] if H.ndim == 3 else err)
    if return_params:
        return out, dict(delta=delta, beta=beta)
    return out


def add_csi_noise(H: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Estimation noise on CSI: CN(0, mean|H|^2 / SNR) per element."""
    var = np.mean(np.abs(H) ** 2) / 10 ** (snr_db / 10)
    return H + np.sqrt(var / 2) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))


def irregular_timestamps(T: int, fs: float, rng: np.random.Generator, jitter_frac: float = 0.3, drop_prob: float = 0.05) -> np.ndarray:
    """Packet arrival times with jitter and dropped packets (Section 9.1).

    Nominal interval 1/fs; each interval is perturbed by +/- jitter_frac and a
    fraction drop_prob of packets is lost (so some gaps are 2x, 3x, ...).
    """
    n_raw = int(T / (1 - drop_prob)) + 10
    dt = (1 / fs) * (1 + jitter_frac * rng.uniform(-1, 1, n_raw))
    t = np.cumsum(dt)
    keep = rng.random(n_raw) > drop_prob
    t = t[keep][:T]
    return t - t[0]


def inject_outliers(x: np.ndarray, rng: np.random.Generator, rate: float = 0.01, scale: float = 8.0) -> np.ndarray:
    """Impulsive bursts (interference, bad packets) for testing the Hampel filter."""
    x = np.array(x, copy=True)
    mask = rng.random(x.shape) < rate
    spread = np.std(np.abs(x)) if np.iscomplexobj(x) else np.std(x)
    x[mask] += scale * spread * rng.choice([-1, 1], size=mask.sum())
    return x
