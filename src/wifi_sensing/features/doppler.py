"""Steps 1.29-1.31 -- Doppler frequency shift (DFS) profiles (Section 11.3).

    f_D(t) = -(1/lambda) d d(t)/dt                           (11.1)

At 5 GHz a path-length rate of 1 m/s gives about 17 Hz. Walking torsos sit at
10-30 Hz, limbs up to 60-80 Hz, breathing well under 1 Hz.

Pipeline: sanitize -> resample -> Hampel -> remove static -> band-pass ->
STFT per subcarrier -> AVERAGE ACROSS SUBCARRIERS (the sqrt(K) SNR win).
"""

from __future__ import annotations

import numpy as np

from ..sanitize import sanitize_conj_unbalanced, sanitize_ratio
from .filters import bandpass
from .hampel import hampel_complex
from .resample import resample_uniform
from .stft import stft


def dfs_profile(csi_sanitised: np.ndarray, fs: float, nperseg: int = 256, noverlap: int | None = None,
                fmax: float = 100.0, window: str = "hann"):
    """Textbook Listing 11.1. csi_sanitised: (T, K) complex, already sanitised and conditioned.

    Returns freqs (F,), times (n,), S (F, n): power spectrogram averaged over subcarriers.
    """
    if noverlap is None:
        noverlap = int(0.9 * nperseg)
    f, t, Z = stft(csi_sanitised, fs, nperseg, noverlap, window)     # Z: (F, n, K)
    P = np.abs(Z) ** 2
    S = P.mean(axis=2) if P.ndim == 3 else P                           # <-- the SNR win (Step 1.30)
    keep = np.abs(f) <= fmax
    return f[keep], t, S[keep]


def dfs_pipeline(csi: np.ndarray, timestamps: np.ndarray, fs: float, band=(2.0, 80.0), nperseg: int = 128,
                 noverlap: int | None = None, fmax: float = 80.0, method: str = "ratio", ref: int = 1):
    """End-to-end DFS from raw multi-antenna CSI (T, K, M) with irregular timestamps.

    method = "ratio"      : q = H_0 / H_ref (preserves Doppler sign to first order)
             "conj"       : amplitude-unbalanced conjugate multiplication, averaged over
                            the non-reference antennas
    """
    if method == "ratio":
        z = sanitize_ratio(csi, num=0 if ref != 0 else 1, den=ref)            # (T, K)
    elif method == "conj":
        cm = sanitize_conj_unbalanced(csi, ref=ref)
        others = [m for m in range(csi.shape[2]) if m != ref]
        z = cm[:, :, others].reshape(csi.shape[0], -1)
    else:
        raise ValueError(method)
    z_u, _ = resample_uniform(z, timestamps, fs)
    z_h, _ = hampel_complex(z_u, window=11, n_sigma=3.0)
    z_b = bandpass(z_h, fs, band[0], band[1], order=4)                        # removes static (DC) too
    return dfs_profile(z_b, fs, nperseg, noverlap, fmax)


def doppler_from_path(d: np.ndarray, fs: float, lam: float) -> np.ndarray:
    """Ground-truth Doppler (11.1) from a path-length time series sampled at fs."""
    return -np.gradient(np.asarray(d, float), 1.0 / fs) / lam


def ridge_frequency(f: np.ndarray, S: np.ndarray, exclude_dc_hz: float = 1.0) -> np.ndarray:
    """Per time frame, the frequency of peak power (ignoring |f| < exclude_dc_hz)."""
    Sx = np.where((np.abs(f) >= exclude_dc_hz)[:, None], S, -np.inf)
    return f[np.argmax(Sx, axis=0)]


def deflection_snr(f: np.ndarray, S: np.ndarray, signal_band, noise_band) -> float:
    """Detection SNR of a spectrogram: (mean signal-bin power - mean noise power) / std(noise power).

    Incoherent averaging of K power spectrograms leaves the noise floor's MEAN
    unchanged but shrinks its FLUCTUATION by sqrt(K): this ratio grows as sqrt(K).
    """
    sig = (f >= signal_band[0]) & (f <= signal_band[1])
    noi = (np.abs(f) >= noise_band[0]) & (np.abs(f) <= noise_band[1])
    noise = S[noi]
    return float((S[sig].mean() - noise.mean()) / noise.std())


def dfs_similarity(f1, t1, S1, f2, t2, S2) -> float:
    """Step 1.31 -- Pearson correlation between two DFS profiles on a common grid.

    Profiles are compared in dB after per-frame normalisation, on the overlap of
    their frequency and time ranges. 1.0 means identical shape.
    """
    from scipy.interpolate import RegularGridInterpolator

    lo_f, hi_f = max(f1.min(), f2.min()), min(f1.max(), f2.max())
    lo_t, hi_t = max(t1.min(), t2.min()), min(t1.max(), t2.max())
    fg = f1[(f1 >= lo_f) & (f1 <= hi_f)]
    tg = t1[(t1 >= lo_t) & (t1 <= hi_t)]

    def norm(S):
        S = S / (S.sum(axis=0, keepdims=True) + 1e-20)
        return 10 * np.log10(S + 1e-12)

    A = RegularGridInterpolator((f1, t1), norm(S1))(np.stack(np.meshgrid(fg, tg, indexing="ij"), -1))
    B = RegularGridInterpolator((f2, t2), norm(S2))(np.stack(np.meshgrid(fg, tg, indexing="ij"), -1))
    return float(np.corrcoef(A.ravel(), B.ravel())[0, 1])
