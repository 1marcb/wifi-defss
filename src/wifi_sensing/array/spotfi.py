"""Steps 1.43-1.47 -- SpotFi joint angle-delay estimation (Chapter 13).

Two independent phase dimensions:
  across antennas    -> angle:  Phi(theta) = exp(-j 2 pi d sin(theta) f / c)
  across subcarriers -> delay:  Omega(tau) = exp(-j 2 pi f_delta tau)       (13.1)

  a(theta, tau) = a_ant(theta) (kron) a_sub(tau)                          (13.2)

Smoothing in two dimensions (Section 13.3.1, with the book's correction):
  a 15-subcarrier x 2-antenna window inside 30 x 3 admits 16 x 2 = 32 shifts,
  so the smoothed CSI matrix is 30 x 32 -- NOT 30 x 30 as the paper's text says.

Time of flight from sanitised phase is RELATIVE: never use it as a range.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

from .music import mdl_order


def spotfi_smoothed_matrix(H: np.ndarray, n_sub_win: int = 15, n_ant_win: int = 2) -> np.ndarray:
    """Textbook Listing 13.1. H: (M, N) one packet. Returns (n_sub_win*n_ant_win, n_shifts).

    Each column is one shifted (antenna, subcarrier) block flattened ANTENNA-MAJOR,
    which matches the Kronecker order a_ant (kron) a_sub.
    """
    M, N = H.shape
    n_sub_shift = N - n_sub_win + 1          # 16 for N=30, win=15
    n_ant_shift = M - n_ant_win + 1          # 2  for M=3,  win=2
    rows = n_sub_win * n_ant_win             # 30 sensors
    cols = n_sub_shift * n_ant_shift         # 32 subarrays  <-- not 30
    X = np.empty((rows, cols), dtype=complex)
    c = 0
    for ai in range(n_ant_shift):
        for si in range(n_sub_shift):
            X[:, c] = H[ai:ai + n_ant_win, si:si + n_sub_win].reshape(-1)
            c += 1
    return X


def joint_steering_vector(theta: float, tau: float, n_ant: int, n_sub: int, d: float = 0.5, df: float = 1.25e6) -> np.ndarray:
    """Step 1.43 -- a(theta, tau) = a_ant (kron) a_sub, Equation (13.2)/(13.3)."""
    a_ant = np.exp(-2j * np.pi * d * np.sin(theta)) ** np.arange(n_ant)
    a_sub = np.exp(-2j * np.pi * df * tau) ** np.arange(n_sub)
    return np.kron(a_ant, a_sub)


def spotfi_music(H: np.ndarray, taus: np.ndarray, thetas: np.ndarray, n_paths: int | None = None, d: float = 0.5,
                 df: float = 1.25e6, n_sub_win: int = 15, n_ant_win: int = 2, forward_backward: bool = False):
    """Step 1.45 -- 2D AoA-ToF pseudo-spectrum (Listing 13.1, vectorised).

    thetas in radians, taus in seconds. Returns (P_db (len(thetas), len(taus)), n_paths used).

    LIMIT OF THE (15 x 2) WINDOW: with a 2-antenna window, two paths at the SAME
    delay span the whole 2-D antenna space, so their angles cannot be separated.
    Use n_ant_win=3 with forward_backward=True (FB restores rank without spending
    antenna aperture) -- see the Step 1.46 experiment.
    """
    X = spotfi_smoothed_matrix(H, n_sub_win, n_ant_win)
    R = (X @ X.conj().T) / X.shape[1]
    if forward_backward:
        J = np.fliplr(np.eye(R.shape[0]))
        R = 0.5 * (R + J @ R.conj() @ J)
    w, V = np.linalg.eigh(R)
    if n_paths is None:
        n_paths = max(1, min(mdl_order(w, X.shape[1]), R.shape[0] - 1))
    En = V[:, : R.shape[0] - n_paths]                                  # (30, r)
    EnH = En.conj().T.reshape(-1, n_ant_win, n_sub_win)               # (r, ant, sub)  antenna-major
    A_ant = np.exp(-2j * np.pi * d * np.sin(thetas))[None, :] ** np.arange(n_ant_win)[:, None]   # (ant, Nth)
    A_sub = np.exp(-2j * np.pi * df * taus)[None, :] ** np.arange(n_sub_win)[:, None]            # (sub, Ntau)
    G = np.einsum("ras,ai,sj->rij", EnH, A_ant, A_sub, optimize=True)  # En^H a(theta, tau)
    P = 1.0 / (np.sum(np.abs(G) ** 2, axis=0) + 1e-12)
    return 10 * np.log10(P / P.max()), n_paths


def find_peaks_2d(P_db: np.ndarray, thetas: np.ndarray, taus: np.ndarray, n_peaks: int = 5, min_db: float = -25.0,
                  size: int = 5, exclude_border: bool = True):
    """Local maxima of a 2D spectrum. Returns array of (theta_deg, tau_ns, height_db), highest first.

    Border maxima are dropped by default: at +/-90 deg (endfire) sin(theta) is flat,
    so the spectrum is flat there and 'maxima' on the grid edge are artefacts.
    """
    is_max = (P_db == maximum_filter(P_db, size=size, mode="nearest")) & (P_db >= min_db)
    if exclude_border:
        is_max[[0, -1], :] = False
        is_max[:, [0, -1]] = False
    i, j = np.nonzero(is_max)
    order = np.argsort(P_db[i, j])[::-1][:n_peaks]
    return np.column_stack([np.rad2deg(thetas[i[order]]), taus[j[order]] * 1e9, P_db[i[order], j[order]]])


def cluster_peaks(peaks: np.ndarray, n_clusters: int = 5, seed: int = 0):
    """Step 1.47 -- Gaussian-mixture clustering of (theta_deg, tau_ns) peaks pooled over packets."""
    from sklearn.mixture import GaussianMixture

    pts = np.asarray(peaks)[:, :2]
    k = int(min(n_clusters, len(pts)))
    scale = np.array([90.0, 100.0])                       # degrees and ns to comparable units
    gm = GaussianMixture(n_components=k, covariance_type="diag", random_state=seed, n_init=3)
    labels = gm.fit_predict(pts / scale)
    return labels


def direct_path_likelihood(peaks: np.ndarray, labels: np.ndarray, w_c: float = 1.0, w_theta: float = 1.0,
                           w_tau: float = 1.0, w_s: float = 1.0):
    """Equation (13.5): likelihood_k = exp(w_C C_k - w_theta sigma_theta_k - w_tau sigma_tau_k - w_s tau_bar_k).

    Each attribute is normalised by its maximum over clusters (as SpotFi does) so
    the weights are dimensionless. Returns (list of cluster dicts, index of best).
    """
    pts = np.asarray(peaks)[:, :2]
    clusters = []
    for k in np.unique(labels):
        p = pts[labels == k]
        clusters.append(dict(label=int(k), size=len(p), theta=float(p[:, 0].mean()), tau=float(p[:, 1].mean()),
                             sd_theta=float(p[:, 0].std()), sd_tau=float(p[:, 1].std())))

    def nz(key):
        v = np.array([c[key] for c in clusters], float)
        return v / (np.abs(v).max() + 1e-12)

    size, sdt, sdtau, tau = nz("size"), nz("sd_theta"), nz("sd_tau"), nz("tau")
    # tau may be negative after sanitisation; shift so the earliest cluster has 0.
    tau = tau - tau.min()
    for c, s, a, b, m in zip(clusters, size, sdt, sdtau, tau):
        c["likelihood"] = float(np.exp(w_c * s - w_theta * a - w_tau * b - w_s * m))
    best = int(np.argmax([c["likelihood"] for c in clusters]))
    return clusters, best
