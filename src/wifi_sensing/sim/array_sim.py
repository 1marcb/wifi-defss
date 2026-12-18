"""Multi-antenna simulation: geometry-consistent CSI, ULA snapshots, SpotFi CSI.

Used by Block C (two antennas sharing a clock, Step 1.15), Block G (MUSIC,
Step 1.36) and Block H (SpotFi, Step 1.43+).
"""

from __future__ import annotations

import numpy as np

from ..constants import C


# --- Ray-based multi-antenna CSI (Step 1.15) -------------------------------

def ula_positions(center, M: int, spacing: float, axis=(0.0, 1.0)) -> np.ndarray:
    """(M, 2) element positions of a uniform linear array centred on `center`."""
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    offs = (np.arange(M) - (M - 1) / 2) * spacing
    return np.asarray(center, float)[None, :] + offs[:, None] * u[None, :]


def geometry_csi_multi(
    p_tx,
    rx_positions: np.ndarray,
    subcarriers: np.ndarray,
    static_reflectors: list[tuple[np.ndarray, complex]],
    dynamic: list[tuple[np.ndarray, float]],
    los_gain: complex = 1.0,
) -> np.ndarray:
    """CSI (T, K, M) from rays: LOS + fixed point reflectors + moving point reflectors.

    static_reflectors : [(position (2,), complex gain)]   -- walls, furniture
    dynamic           : [(trajectory (T, 2), real gain)]   -- body parts; amplitude g / d^2
    Every path is computed to every antenna's true position, so inter-antenna
    phase differences are physically consistent with the arrival angles.
    """
    p_tx = np.asarray(p_tx, float)
    f = np.asarray(subcarriers)[None, :, None]             # (1, K, 1)
    rx = np.asarray(rx_positions, float)                   # (M, 2)
    T = dynamic[0][0].shape[0] if dynamic else 1

    d_los = np.linalg.norm(rx - p_tx, axis=1)              # (M,)
    H = los_gain * np.exp(-2j * np.pi * f * (d_los / C)[None, None, :])
    for pos, g in static_reflectors:
        pos = np.asarray(pos, float)
        d = np.linalg.norm(pos - p_tx) + np.linalg.norm(rx - pos, axis=1)
        H = H + g * np.exp(-2j * np.pi * f * (d / C)[None, None, :])
    H = np.broadcast_to(H, (T, f.shape[1], rx.shape[0])).copy()

    for traj, g in dynamic:
        traj = np.asarray(traj, float)                      # (T, 2)
        d = np.linalg.norm(traj - p_tx, axis=1)[:, None] + np.linalg.norm(rx[None, :, :] - traj[:, None, :], axis=2)
        amp = g / d**2                                      # (T, M)
        H += amp[:, None, :] * np.exp(-2j * np.pi * f * (d / C)[:, None, :])
    return H


def two_antenna_breathing_scene(fc: float, lam: float, T: int = 600, fs: float = 20.0, rate_hz: float = 0.25,
                                displacement: float = 5e-3, K: int = 30, spacing_hz: float = 625e3, seed: int = 7,
                                wall_gains=(0.25, 0.2)):
    """Scene for Steps 1.15-1.18: one TX, a 2-antenna RX (lambda/2 apart), a breathing chest.

    Returns dict(H (T, K, 2) clean CSI, t, subcarriers, ...). Both antennas share
    a clock, so impairments added later are identical on both. Stronger
    `wall_gains` (comparable to the LOS) create frequency-selective deep fades.
    """
    from .geometry import breathing, fresnel_normal

    rng = np.random.default_rng(seed)
    p_tx = np.array([0.0, 0.0])
    rx = ula_positions([4.0, 0.0], 2, lam / 2, axis=(0.0, 1.0))
    subs = fc + (np.arange(K) - K // 2) * spacing_hz
    walls = [(np.array([2.0, 3.0]), wall_gains[0] * np.exp(1j * rng.uniform(0, 2 * np.pi))),
             (np.array([-1.0, -2.0]), wall_gains[1] * np.exp(1j * rng.uniform(0, 2 * np.pi)))]
    t = np.arange(T) / fs
    chest0 = np.array([2.0, 1.2])
    chest = breathing(t, chest0, fresnel_normal(chest0, p_tx, rx.mean(0)), displacement, rate_hz)
    H = geometry_csi_multi(p_tx, rx, subs, walls, [(chest, 1.5)])
    return dict(H=H, t=t, subcarriers=subs, p_tx=p_tx, rx=rx, chest=chest, fs=fs, rate_hz=rate_hz)


# --- Narrowband ULA snapshots (Step 1.36) ----------------------------------

def steering_matrix(angles_deg, M: int, d_over_lambda: float = 0.5) -> np.ndarray:
    """A = [a(theta_1) ... a(theta_L)], shape (M, L). Equation (12.1)."""
    th = np.deg2rad(np.atleast_1d(angles_deg))
    m = np.arange(M)[:, None]
    return np.exp(-2j * np.pi * d_over_lambda * m * np.sin(th)[None, :])


def ula_snapshots(
    angles_deg,
    M: int,
    T: int,
    snr_db: float,
    rng: np.random.Generator,
    d_over_lambda: float = 0.5,
    coherent: bool = False,
    coherent_coeffs=None,
    powers=None,
):
    """x(t) = A s(t) + n(t)  (Equation 12.3). Returns (X (M, T), A (M, L)).

    Sources are unit-power complex Gaussian. SNR is per source per element.
    coherent=True makes every source a scaled copy of source 0 -- a multipath
    reflection of the same transmission, e.g. s2 = 0.8 e^{j1.1} s1 (Section 12.4).
    """
    A = steering_matrix(angles_deg, M, d_over_lambda)
    L = A.shape[1]
    p = np.ones(L) if powers is None else np.asarray(powers, float)
    S = (rng.standard_normal((L, T)) + 1j * rng.standard_normal((L, T))) / np.sqrt(2)
    if coherent:
        coeffs = [0.8 * np.exp(1j * 1.1)] * (L - 1) if coherent_coeffs is None else coherent_coeffs
        S = np.vstack([S[0]] + [c * S[0] for c in coeffs])
    S = np.sqrt(p)[:, None] * S
    noise_var = 10 ** (-snr_db / 10)
    N = np.sqrt(noise_var / 2) * (rng.standard_normal((M, T)) + 1j * rng.standard_normal((M, T)))
    return A @ S + N, A


# --- SpotFi CSI model (Step 1.43) ------------------------------------------

def spotfi_csi(angles_deg, delays_s, gains, M: int = 3, N: int = 30, df: float = 1.25e6, d_over_lambda: float = 0.5) -> np.ndarray:
    """Single-packet multipath CSI, shape (M, N):

        H[m, n] = sum_l a_l Phi(theta_l)^m Omega(tau_l)^n
        Phi = exp(-j 2 pi d sin(theta) / lambda),  Omega = exp(-j 2 pi df tau)   (13.1)

    df is the spacing between REPORTED subcarriers (Intel 5300 at 40 MHz: 4 x 312.5 kHz).
    """
    th = np.deg2rad(np.asarray(angles_deg, float))
    tau = np.asarray(delays_s, float)
    a = np.asarray(gains, complex)
    m = np.arange(M)[:, None, None]
    n = np.arange(N)[None, :, None]
    phi = np.exp(-2j * np.pi * d_over_lambda * np.sin(th))[None, None, :]
    om = np.exp(-2j * np.pi * df * tau)[None, None, :]
    return np.sum(a[None, None, :] * phi**m * om**n, axis=2)


def spotfi_packets(angles_deg, delays_s, gains, n_packets: int, snr_db: float, rng: np.random.Generator,
                   M: int = 3, N: int = 30, df: float = 1.25e6, sto_std_s: float = 0.0,
                   gain_jitter: float = 0.1, angle_jitter_deg=0.0, delay_jitter_s=0.0) -> np.ndarray:
    """(P, M, N) packets: same geometry, per-packet noise, small gain jitter and optional STO.

    A per-packet timing offset adds the same extra delay to every path on every
    antenna (shared clock), so it shifts all tau equally. angle/delay jitter
    (scalars or per-path arrays) model reflections that are less stable from
    packet to packet than the direct path -- the premise of SpotFi's likelihood.
    """
    L = len(gains)
    aj = np.broadcast_to(np.asarray(angle_jitter_deg, float), (L,))
    dj = np.broadcast_to(np.asarray(delay_jitter_s, float), (L,))
    out = []
    for _ in range(n_packets):
        g = np.asarray(gains, complex) * (1 + gain_jitter * (rng.standard_normal(L) + 1j * rng.standard_normal(L)) / np.sqrt(2))
        sto = rng.normal(0, sto_std_s) if sto_std_s > 0 else 0.0
        ang = np.asarray(angles_deg, float) + aj * rng.standard_normal(L)
        dly = np.asarray(delays_s, float) + dj * rng.standard_normal(L) + sto
        H = spotfi_csi(ang, dly, g, M, N, df)
        var = np.mean(np.abs(H) ** 2) / 10 ** (snr_db / 10)
        H = H + np.sqrt(var / 2) * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
        out.append(H)
    return np.stack(out)
