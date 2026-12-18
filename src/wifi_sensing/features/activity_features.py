"""Step 1.32 -- handcrafted features from a Doppler spectrogram (Section 11.5).

Start with handcrafted features and an SVM: far easier to debug than a CNN and
often competitive on datasets of this size.
"""

from __future__ import annotations

import numpy as np

BAND_EDGES = np.array([-60, -35, -20, -10, -3, 3, 10, 20, 35, 60], dtype=float)

FEATURE_NAMES = (
    ["log_energy", "energy_cv", "torso_freq", "signed_centroid", "doppler_bandwidth",
     "asymmetry", "f95", "duration", "centroid_std", "energy_periodicity",
     "pos_neg_corr", "centroid_sign_rate", "balance_std"]
    + [f"band_{lo:+.0f}_{hi:+.0f}" for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:])]
)


def noise_floor_estimate(S: np.ndarray, pct: float = 20.0) -> float:
    """Spectrogram noise floor: a low percentile, so strong motion does not inflate it."""
    return float(np.percentile(S, pct))


def extract_features(f: np.ndarray, S: np.ndarray, exclude_dc_hz: float = 2.0, noise_floor: float | None = None) -> np.ndarray:
    """f: (F,) signed Hz; S: (F, n_frames) power. Returns a vector aligned with FEATURE_NAMES.

    torso frequency    power-weighted mean |f|      (centroid)
    Doppler bandwidth  power-weighted std of f      (whole-body vs limb)
    asymmetry          (P+ - P-) / (P+ + P-)        (approaching vs receding; needs a
                                                     sign-preserving sanitisation)
    duration           fraction of frames above 3x the noise floor
    pos_neg_corr       correlation over time of +f and -f energy (clap: together; push-pull: alternating)
    centroid_sign_rate how often the Doppler centroid changes sign per frame
    balance_std        how much the +/- energy balance swings over time
    band_*             normalised log power in fixed Doppler bands
    All features are invariant to where the gesture starts inside the window.
    """
    keep = np.abs(f) >= exclude_dc_hz
    f, S = f[keep], S[keep]
    floor = noise_floor_estimate(S) if noise_floor is None else noise_floor
    P = np.clip(S - floor, 0, None) + 1e-20

    e_t = P.sum(axis=0)                                   # energy per frame
    w = P / P.sum()
    absf = np.abs(f)[:, None]
    torso = float(np.sum(w * absf))
    centroid = float(np.sum(w * f[:, None]))
    bandwidth = float(np.sqrt(np.sum(w * (f[:, None] - centroid) ** 2)))
    pos, neg = P[f > 0].sum(), P[f < 0].sum()
    asym = float((pos - neg) / (pos + neg))
    # 95th percentile of |f| weighted by power
    pf = P.sum(axis=1)
    order = np.argsort(np.abs(f))
    c = np.cumsum(pf[order]) / pf.sum()
    f95 = float(np.abs(f)[order][np.searchsorted(c, 0.95).clip(0, len(c) - 1)])
    duration = float(np.mean(S.sum(axis=0) > 3 * floor * S.shape[0]))
    frame_centroid = (P * f[:, None]).sum(axis=0) / P.sum(axis=0)
    centroid_std = float(np.std(frame_centroid))
    e = e_t - e_t.mean()
    ac = np.correlate(e, e, mode="full")[e.size - 1:]
    periodicity = float(ac[1:].max() / (ac[0] + 1e-20)) if e.size > 2 else 0.0
    e_pos, e_neg = P[f > 0].sum(axis=0), P[f < 0].sum(axis=0)
    pos_neg_corr = float(np.corrcoef(e_pos, e_neg)[0, 1]) if e_pos.std() > 0 and e_neg.std() > 0 else 0.0
    sign_rate = float(np.mean(np.diff(np.sign(frame_centroid)) != 0)) if frame_centroid.size > 1 else 0.0
    balance_std = float(np.std((e_pos - e_neg) / (e_pos + e_neg)))

    bands = []
    for lo, hi in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        m = (f >= lo) & (f < hi)
        bands.append(P[m].sum() if m.any() else 0.0)
    bands = np.log10(np.array(bands) / P.sum() + 1e-6)
    return np.concatenate([[np.log10(P.sum()), e_t.std() / (e_t.mean() + 1e-20), torso, centroid, bandwidth,
                            asym, f95, duration, centroid_std, periodicity, pos_neg_corr, sign_rate, balance_std],
                           bands])


def window_frames(times: np.ndarray, window_s: float, hop_s: float):
    """Split a spectrogram's frames into analysis windows. Yields boolean masks over frames."""
    start = times[0]
    while start + window_s <= times[-1] + 1e-9:
        yield (times >= start) & (times < start + window_s)
        start += hop_s
