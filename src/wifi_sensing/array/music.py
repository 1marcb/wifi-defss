"""Steps 1.37-1.39 -- covariance, eigendecomposition and the MUSIC pseudo-spectrum (Section 12.2).

The central argument (write it on a whiteboard):
  R = A R_s A^H + sigma^2 I.  A R_s A^H has rank L, so R has L eigenvalues > sigma^2
  and M - L equal to sigma^2. The L large eigenvectors span the columns of A (the
  signal subspace); the rest, E_n, span the noise subspace. R is Hermitian, so the
  two are orthogonal, hence for every true source:

      a^H(theta_l) E_n = 0                                          (12.6)

  P_MUSIC(theta) = 1 / (a^H E_n E_n^H a)                            (12.7)

Peak LOCATIONS are meaningful; peak HEIGHTS are not power.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .steering import steering_matrix


def sample_covariance(X: np.ndarray) -> np.ndarray:
    """R_hat = (1/T) sum x x^H  (12.5). X: (M, T) snapshots."""
    return (X @ X.conj().T) / X.shape[1]


def _info_criterion(eigvals, T: int, penalty):
    mu = np.sort(np.real(eigvals))[::-1]
    M = len(mu)
    scores = []
    for k in range(M):
        tail = np.maximum(mu[k:], 1e-15)
        n = tail.size
        gm = np.exp(np.mean(np.log(tail)))
        am = np.mean(tail)
        scores.append(-T * n * np.log(gm / am) + penalty(k, M, T))
    return int(np.argmin(scores)), np.array(scores)


def mdl_order(eigvals, T: int) -> int:
    """Minimum description length source count (12.8). Conservative; good at moderate T."""
    return _info_criterion(eigvals, T, lambda k, M, T: 0.5 * k * (2 * M - k) * np.log(T))[0]


def aic_order(eigvals, T: int) -> int:
    """Akaike information criterion source count (Wax-Kailath form, halved to match MDL's
    likelihood term): -T(M-k) log(gm/am) + k(2M-k). Tends to overestimate at high T."""
    return _info_criterion(eigvals, T, lambda k, M, T: k * (2 * M - k))[0]


def noise_subspace(R: np.ndarray, n_sources: int) -> np.ndarray:
    """Eigenvectors of the M - n_sources smallest eigenvalues (eigh sorts ascending)."""
    w, V = np.linalg.eigh(R)
    return V[:, : R.shape[0] - n_sources]


def music_spectrum(R: np.ndarray, n_sources: int | None = None, n_grid: int = 721, T: int | None = None,
                   d_over_lambda: float = 0.5):
    """Textbook Listing 12.1, vectorised. Returns (thetas_rad, pseudo-spectrum in dB, max = 0 dB)."""
    M = R.shape[0]
    if n_sources is None:
        w = np.linalg.eigvalsh(R)
        n_sources = max(1, min(mdl_order(w, T if T else 100), M - 1))
    En = noise_subspace(R, n_sources)
    thetas = np.linspace(-np.pi / 2, np.pi / 2, n_grid)
    A = steering_matrix(thetas, M, d_over_lambda)
    denom = np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)           # a^H En En^H a = ||En^H a||^2
    P = 1.0 / (denom + 1e-12)
    return thetas, 10 * np.log10(P / P.max())


def bartlett_spectrum(R: np.ndarray, n_grid: int = 721, d_over_lambda: float = 0.5):
    """Conventional (delay-and-sum) beamformer a^H R a / M^2 -- the resolution baseline."""
    M = R.shape[0]
    thetas = np.linspace(-np.pi / 2, np.pi / 2, n_grid)
    A = steering_matrix(thetas, M, d_over_lambda)
    P = np.real(np.sum(A.conj() * (R @ A), axis=0)) / M**2
    return thetas, 10 * np.log10(np.maximum(P, 1e-15) / P.max())


def find_doa_peaks(thetas: np.ndarray, P_db: np.ndarray, n_peaks: int, min_prominence_db: float = 0.5) -> np.ndarray:
    """Angles (degrees) of the n highest local maxima, sorted ascending."""
    idx, props = find_peaks(P_db, prominence=min_prominence_db)
    if idx.size == 0:
        return np.array([])
    top = idx[np.argsort(P_db[idx])[::-1][:n_peaks]]
    return np.sort(np.rad2deg(thetas[top]))


def resolved(thetas, P_db, true_deg, dip_db: float = 3.0) -> bool:
    """Two sources are resolved if two peaks lie near the true angles with a >= dip_db dip between them."""
    t1, t2 = sorted(true_deg)
    sep = t2 - t1
    peaks = find_doa_peaks(thetas, P_db, 2, min_prominence_db=0.1)
    if peaks.size < 2:
        return False
    if abs(peaks[0] - t1) > sep / 2 or abs(peaks[1] - t2) > sep / 2:
        return False
    deg = np.rad2deg(thetas)
    between = (deg >= peaks[0]) & (deg <= peaks[1])
    valley = P_db[between].min()
    lower_peak = min(np.interp(peaks, deg, P_db))
    return bool(lower_peak - valley >= dip_db)
