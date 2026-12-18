"""Steps 1.7-1.12 -- geometry-driven CSI: bistatic path length, Fresnel zones, sensitivity.

    d(t) = ||p(t) - p_T|| + ||p_R - p(t)||                     (7.1)
    H(f, t) = H_s(f) + a(t) exp(-j 2 pi f d(t) / c)            (7.2), (7.3)
    n-th Fresnel boundary: d = ||p_R - p_T|| + n lambda / 2    (7.4)
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from ..constants import C, SUBCARRIER_SPACING


def subcarrier_freqs(fc: float, K: int = 57, spacing: float = SUBCARRIER_SPACING) -> np.ndarray:
    """K absolute subcarrier frequencies centred on fc (Listing 7.1 uses K = 57)."""
    return fc + (np.arange(K) - K // 2) * spacing


def path_length(p, p_tx, p_rx) -> np.ndarray:
    """Step 1.7 -- bistatic path length TX -> target -> RX. p: (T, 2) or (2,)."""
    p = np.atleast_2d(p)
    return np.linalg.norm(p - p_tx, axis=-1) + np.linalg.norm(np.asarray(p_rx) - p, axis=-1)


def static_channel(subcarriers: np.ndarray, static_taps: dict[float, complex]) -> np.ndarray:
    """H_s(f) from {delay_s: complex gain}. Returns (1, K)."""
    f = np.asarray(subcarriers)[None, :]
    H_s = np.zeros((1, f.shape[1]), dtype=complex)
    for tau, a in static_taps.items():
        H_s = H_s + a * np.exp(-2j * np.pi * f * tau)
    return H_s


def csi_from_geometry(traj, p_tx, p_rx, fc, subcarriers, static_taps, refl_gain: float = 0.1) -> np.ndarray:
    """Step 1.8 (Listing 7.1) -- CSI of a point reflector moving along `traj`.

    traj        : (T, 2) target positions over time, metres
    subcarriers : (K,) absolute frequencies, Hz
    static_taps : {delay_s: complex gain}
    returns     : (T, K) complex CSI
    `fc` is kept for API symmetry with the book; the subcarriers carry the frequencies.
    """
    d = path_length(traj, p_tx, p_rx)             # (T,)
    tau_dyn = d / C
    f = np.asarray(subcarriers)[None, :]           # (1, K)
    H_s = static_channel(subcarriers, static_taps)
    amp = refl_gain / (d**2)[:, None]              # free-space-like loss on the reflected path
    H_d = amp * np.exp(-2j * np.pi * f * tau_dyn[:, None])
    return H_s + H_d


def default_static_taps(p_tx, p_rx, los_gain: complex = 1.0, wall: tuple[float, complex] = (12.0, 0.3 * np.exp(1j * 0.7))):
    """Line of sight plus one wall bounce (Listing 7.1)."""
    D = float(np.linalg.norm(np.asarray(p_rx) - np.asarray(p_tx)))
    return {D / C: los_gain, wall[0] / C: wall[1]}


# --- trajectories -----------------------------------------------------------

def perpendicular_walk(t: np.ndarray, x: float = 2.0, y0: float = 0.3, y1: float = 2.3) -> np.ndarray:
    """Step 1.9 -- walk along x = const from y0 to y1 (perpendicular to a link on the x-axis)."""
    return np.stack([np.full_like(t, x), np.linspace(y0, y1, t.size)], axis=1)


def fresnel_normal(p, p_tx, p_rx) -> np.ndarray:
    """Unit gradient of d(p): the direction that crosses Fresnel zones fastest."""
    p = np.asarray(p, dtype=float)
    g = (p - p_tx) / np.linalg.norm(p - p_tx) + (p - p_rx) / np.linalg.norm(p - p_rx)
    return g / np.linalg.norm(g)


def breathing(t: np.ndarray, center, direction, displacement: float = 5e-3, rate_hz: float = 0.25) -> np.ndarray:
    """Step 1.12 -- chest moving sinusoidally with `displacement` peak-to-peak along `direction`."""
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    s = 0.5 * displacement * np.sin(2 * np.pi * rate_hz * t)
    return np.asarray(center, dtype=float)[None, :] + s[:, None] * u[None, :]


# --- Fresnel zones ----------------------------------------------------------

def fresnel_zone_number(p, p_tx, p_rx, lam: float) -> np.ndarray:
    """Continuous zone coordinate (d - D) / (lambda/2). Integer values are zone boundaries."""
    D = np.linalg.norm(np.asarray(p_rx) - np.asarray(p_tx))
    return (path_length(p, p_tx, p_rx) - D) / (lam / 2)


def fresnel_ellipse(p_tx, p_rx, n: int, lam: float, num: int = 400) -> np.ndarray:
    """Boundary of the n-th Fresnel zone as a (num, 2) polyline (Equation 7.4)."""
    p_tx, p_rx = np.asarray(p_tx, float), np.asarray(p_rx, float)
    D = np.linalg.norm(p_rx - p_tx)
    a = (D + n * lam / 2) / 2                       # semi-major axis
    c = D / 2                                       # focal distance
    b = np.sqrt(a**2 - c**2)                        # semi-minor axis
    ang = np.arctan2(*(p_rx - p_tx)[::-1])
    th = np.linspace(0, 2 * np.pi, num)
    xy = np.stack([a * np.cos(th), b * np.sin(th)], axis=1)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return (xy @ R.T) + (p_tx + p_rx) / 2


def count_fringes(amplitude: np.ndarray, prominence_frac: float = 0.05) -> int:
    """Step 1.9 -- count amplitude extrema (peaks + troughs) of one subcarrier over time.

    Each lambda/2 of path-length change moves the dynamic phasor by pi relative to
    the static one: constructive -> destructive. So one extremum per zone crossed.
    """
    a = np.asarray(amplitude, float)
    a = a - a.mean()
    prom = prominence_frac * (a.max() - a.min())
    n_peaks = find_peaks(a, prominence=prom)[0].size
    n_troughs = find_peaks(-a, prominence=prom)[0].size
    return int(n_peaks + n_troughs)


def expected_fringes(d: np.ndarray, lam: float) -> float:
    """Step 1.10 -- independent count: total path-length travel divided by lambda/2."""
    return float(np.sum(np.abs(np.diff(d))) / (lam / 2))


# --- Step 1.11: sensitivity map --------------------------------------------

def sensitivity_map(p_tx, p_rx, fc, subcarriers, static_taps, extent, n: int | tuple[int, int] = 160,
                    eps: float = 0.01, refl_gain: float = 0.1, chunk_points: int = 40_000):
    """Listing 7.2, vectorised: mean | |H(p + eps*y_hat)| - |H(p)| | over subcarriers.

    extent = (xmin, xmax, ymin, ymax); n = points per axis, or (nx, ny).
    Returns xs, ys, S with S[i, j] at (xs[j], ys[i]).

    RESOLUTION WARNING: zones near the link are ~lambda/2 / 0.9 ~ 3 cm wide at
    5.8 GHz, so the grid step must be well under that (lambda/8 ~ 6 mm or finer),
    or the map shows moire rings instead of Fresnel ellipses. Points are
    processed in chunks so fine grids fit in memory.
    """
    nx, ny = (n, n) if np.isscalar(n) else n
    xs = np.linspace(extent[0], extent[1], nx)
    ys = np.linspace(extent[2], extent[3], ny)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    S = np.empty(pts.shape[0])
    for s in range(0, pts.shape[0], chunk_points):
        p = pts[s:s + chunk_points]
        H1 = csi_from_geometry(p, p_tx, p_rx, fc, subcarriers, static_taps, refl_gain)
        H2 = csi_from_geometry(p + np.array([0.0, eps]), p_tx, p_rx, fc, subcarriers, static_taps, refl_gain)
        S[s:s + chunk_points] = np.mean(np.abs(np.abs(H2) - np.abs(H1)), axis=1)
    return xs, ys, S.reshape(ny, nx)


def dominant_zone_period(ys: np.ndarray, s: np.ndarray, x: float, p_tx, p_rx, lam: float) -> float:
    """Spatial period of a sensitivity profile along x = const, in units of Fresnel zones.

    Re-samples the profile onto a uniform zone-number grid and returns the period
    of the strongest Fourier component. Fresnel physics predicts 1.0: one dark
    band (blind spot) per zone, because the dynamic phase advances by pi per zone.
    """
    z = fresnel_zone_number(np.stack([np.full_like(ys, x), ys], 1), p_tx, p_rx, lam)
    order = np.argsort(z)
    zg = np.linspace(z[order][0], z[order][-1], 4096)
    sg = np.interp(zg, z[order], s[order])
    sg = sg - sg.mean()
    spec = np.abs(np.fft.rfft(sg * np.hanning(sg.size)))
    freqs = np.fft.rfftfreq(sg.size, zg[1] - zg[0])                # cycles per zone
    k = np.argmax(spec[1:]) + 1
    return float(1.0 / freqs[k])
