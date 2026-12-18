"""Method 2 -- conjugate multiplication across antennas (Section 8.4).

    H_1 H_2^* = |H_1||H_2| exp(j(angle H_1 - angle H_2))          (8.8)

The impairment exp(-j(2 pi k delta / N + beta)) is identical on both antennas
of one card, so it cancels exactly. What survives is the phase DIFFERENCE --
precisely the quantity that encodes angle of arrival.

Requires antennas on the SAME radio. Two ESP32 boards cannot be combined this way.
"""

from __future__ import annotations

import numpy as np


def sanitize_conj(H: np.ndarray, ref: int = 1) -> np.ndarray:
    """Textbook Listing 8.1: multiply every antenna by conj(reference). H: (T, K, M)."""
    return H * np.conj(H[:, :, [ref]])


def sanitize_conj_unbalanced(H: np.ndarray, ref: int = 1, beta_scale: float = 1000.0) -> np.ndarray:
    """Conjugate multiplication with amplitude unbalancing (IndoTrack idea, Section 8.4.1).

    Plain H1 H2* contains S1 D2* (Doppler -fD) and D1 S2* (+fD) with similar
    weight: a mirror-symmetric spectrum. Subtracting a constant alpha from the
    target antenna's amplitude and adding a large beta to the reference's makes
    one cross term dominate, so the SIGN of the Doppler shift survives.
    Widely used in Widar-style DFS extraction; verify against the reference code
    before claiming identical behaviour.
    """
    amp = np.abs(H)
    alpha = amp.min(axis=(0, 1), keepdims=True)
    beta = beta_scale * alpha
    target = (amp - alpha) * np.exp(1j * np.angle(H))
    reference = (amp[:, :, [ref]] + beta[:, :, [ref]]) * np.exp(1j * np.angle(H[:, :, [ref]]))
    return target * np.conj(reference)
