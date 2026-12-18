"""Method 1 -- linear fit and detrending (Section 8.3).

Removes:  STO, SFO, constant offsets.
Destroys: the true time-of-flight (it is also linear in k).
Use for:  respiration, activity -- anything where relative change over time matters.
"""

from __future__ import annotations

import numpy as np


def sanitize_linear(H: np.ndarray, subcarrier_idx: np.ndarray | None = None) -> np.ndarray:
    """Closed form (PinLoc), Equations (8.4)-(8.6), with subcarrier indices CENTRED on zero.

    Unwrap across subcarriers (axis 1), slope from the end points, offset from
    the mean, subtract. H: (T, K) or (T, K, M).

    Why centred: the offset alpha_0 = mean(phase) is only the line's intercept
    when sum(k) = 0 -- true for 802.11 indices, which are symmetric about DC.
    Listing 8.1 uses f = arange(K) instead, which leaves a residual constant
    -slope * mean(f) per packet; the slope is random per packet (STO), so the
    output keeps a random per-packet phase. See `sanitize_linear_listing_8_1`.
    """
    K = H.shape[1]
    k = np.arange(K, dtype=float) if subcarrier_idx is None else np.asarray(subcarrier_idx, float)
    shape = (1, K) + (1,) * (H.ndim - 2)
    kc = (k - k.mean()).reshape(shape)
    phase = np.unwrap(np.angle(H), axis=1)
    a1 = (phase[:, -1:] - phase[:, :1]) / (k[-1] - k[0])                # (8.4) slope per index
    a0 = phase.mean(axis=1, keepdims=True)                              # (8.5) intercept, since sum(kc) = 0
    corrected = phase - (a1 * kc + a0)                                  # (8.6)
    return np.abs(H) * np.exp(1j * corrected)


def sanitize_linear_listing_8_1(H: np.ndarray) -> np.ndarray:
    """Listing 8.1 exactly as printed -- kept to document its flaw (uncentred f = arange(K)).

    The Step 1.17 benchmark shows it never beats raw phase by much; use
    `sanitize_linear` (centred) or `sanitize_linear_lstsq` instead.
    """
    phase = np.unwrap(np.angle(H), axis=1)
    K = H.shape[1]
    f = np.arange(K).reshape((1, K) + (1,) * (H.ndim - 2))
    a1 = (phase[:, -1:] - phase[:, :1]) / (2 * np.pi * K)
    a0 = phase.mean(axis=1, keepdims=True)
    corrected = phase - (2 * np.pi * a1 * f + a0)
    return np.abs(H) * np.exp(1j * corrected)


def sanitize_linear_lstsq(H: np.ndarray, subcarrier_idx: np.ndarray | None = None) -> np.ndarray:
    """Least-squares variant: fit phase = slope*k + offset over ALL subcarriers.

    More robust than the end-point slope in (8.4) when the edge subcarriers are
    noisy, and it handles non-uniform subcarrier indices (e.g. Intel 5300 grouping).
    """
    K = H.shape[1]
    k = np.arange(K, dtype=float) if subcarrier_idx is None else np.asarray(subcarrier_idx, float)
    phase = np.unwrap(np.angle(H), axis=1)
    kc = k - k.mean()
    shape = (1, K) + (1,) * (H.ndim - 2)
    kc_b = kc.reshape(shape)
    slope = np.sum(phase * kc_b, axis=1, keepdims=True) / np.sum(kc**2)
    offset = phase.mean(axis=1, keepdims=True)
    return np.abs(H) * np.exp(1j * (phase - slope * kc_b - offset))


def sanitize_linear_multi(H: np.ndarray, subcarrier_idx: np.ndarray | None = None, return_slope: bool = False):
    """SpotFi's version, Equation (8.7): ONE common slope per packet across all antennas.

    H: (K, M) single packet or (T, K, M). Only the slope is removed, so the
    phase DIFFERENCES between antennas -- the angle-of-arrival information --
    survive untouched.
    """
    single = H.ndim == 2
    Hs = H[None] if single else H
    T, K, M = Hs.shape
    k = np.arange(K, dtype=float) if subcarrier_idx is None else np.asarray(subcarrier_idx, float)
    phase = np.unwrap(np.angle(Hs), axis=1)                               # (T, K, M)
    kc = k - k.mean()
    # Pooled LS slope with per-antenna intercepts (equal x-grid per antenna, so
    # 2*pi unwrap offsets between antennas do not bias the slope).
    pc = phase - phase.mean(axis=1, keepdims=True)
    slope = np.einsum("tkm,k->t", pc, kc) / (M * np.sum(kc**2))           # (T,)
    out = np.abs(Hs) * np.exp(1j * (phase - slope[:, None, None] * kc[None, :, None]))
    out = out[0] if single else out
    return (out, slope) if return_slope else out
