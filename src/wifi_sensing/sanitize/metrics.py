"""Ground-truth metrics for Steps 1.17-1.18: phase RMSE and the Moebius arc analysis."""

from __future__ import annotations

import numpy as np


def phase_rmse(H_est: np.ndarray, H_true: np.ndarray) -> float:
    """Textbook Listing 8.2: RMS phase error after removing one global constant offset.

    Purely random phase gives about pi / sqrt(3) = 1.81 rad (uniform on [-pi, pi)).
    """
    d = np.angle(H_est * np.conj(H_true))
    d = d - np.angle(np.exp(1j * d).mean())
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(np.sqrt(np.mean(d**2)))


def fit_circle(z: np.ndarray):
    """Algebraic (Kasa) least-squares circle fit to complex points. Returns (center, radius)."""
    x, y = np.real(z).ravel(), np.imag(z).ravel()
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x**2 + y**2
    (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = D / 2, E / 2
    r = np.sqrt(F + cx**2 + cy**2)
    return complex(cx, cy), float(r)


def arc_angle(z: np.ndarray, center: complex) -> float:
    """Angular extent (rad) of a trajectory as seen from `center` (peak-to-peak, unwrapped)."""
    ang = np.unwrap(np.angle(np.asarray(z) - center))
    return float(ang.max() - ang.min())


def mobius_amplification(H1: np.ndarray, H2: np.ndarray, d: np.ndarray, lam: float):
    """Step 1.18 for one subcarrier time series.

    H1, H2 : (T,) CSI on two antennas;  d : (T,) dynamic path length;  lam : wavelength.
    Compares the arc swept by the ratio q = H1/H2 (seen from its fitted circle's
    centre) with the arc swept by the dynamic phasor z itself (2 pi * pp(d) / lam),
    and the raw phase swing of q with that of a single antenna.
    """
    q = H1 / H2
    c, r = fit_circle(q)
    q_arc = arc_angle(q, c)
    z_arc = 2 * np.pi * (d.max() - d.min()) / lam
    single_swing = float(np.ptp(np.unwrap(np.angle(H1))))
    ratio_swing = float(np.ptp(np.unwrap(np.angle(q))))
    return dict(q=q, center=c, radius=r, q_arc=q_arc, z_arc=z_arc, arc_gain=q_arc / z_arc,
                single_phase_swing=single_swing, ratio_phase_swing=ratio_swing,
                phase_swing_gain=ratio_swing / max(single_swing, 1e-12))
