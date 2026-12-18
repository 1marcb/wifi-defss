"""Block G -- MUSIC from first principles (Chapter 12, Steps 1.35-1.42).

Checkpoint G: MUSIC works on synthetic data and on real three-antenna data.
This checkpoint is the Phase 5 buy trigger.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from wifi_sensing.array import (aic_order, array_factor, bartlett_spectrum, find_doa_peaks, half_power_beamwidth_deg,
                                mdl_order, music_spectrum, resolved, sample_covariance, spatial_smooth,
                                steering_vector)
from wifi_sensing.io import load_signfi, signfi_path
from wifi_sensing.sim.array_sim import ula_snapshots

from .common import banner, save, write_metrics

BLOCK = "block_g_music"
M = 3


def step_1_35_steering_vector():
    """Numerical companions to the on-paper derivation: phase step and spatial aliasing."""
    th = np.deg2rad(30.0)
    a = steering_vector(th, M)
    step = float(np.angle(a[1] / a[0]))
    alias_lambda = float(np.max(np.abs(steering_vector(th, M, 1.0) - steering_vector(-th, M, 1.0))))
    alias_half = float(np.max(np.abs(steering_vector(th, M, 0.5) - steering_vector(-th, M, 0.5))))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    grid = np.deg2rad(np.linspace(-90, 90, 721))
    for d in [0.25, 0.5, 1.0]:
        ax.plot(np.rad2deg(grid), 20 * np.log10(array_factor(grid, 8, d, steer=th) + 1e-6), label=f"d = {d:g} lambda")
    ax.set(ylim=(-40, 1), xlabel="angle (deg)", ylabel="dB", title="Step 1.35: 8-element beam steered to 30 deg -- d > lambda/2 aliases")
    ax.legend(fontsize=7)
    return fig, dict(phase_step_rad=step, expected=-np.pi * np.sin(th), alias_diff_d_lambda=alias_lambda,
                     alias_diff_d_half=alias_half, hpbw_m3_deg=half_power_beamwidth_deg(M))


def step_1_36_1_38_basic(seed: int = 0):
    """Three elements, two uncorrelated sources at -20 and +35 deg, 20 dB, 500 snapshots."""
    rng = np.random.default_rng(seed)
    X, _ = ula_snapshots([-20, 35], M, 500, 20, rng)
    R = sample_covariance(X)
    w = np.sort(np.linalg.eigvalsh(R))[::-1]
    th, P = music_spectrum(R, n_sources=None, T=500)
    _, B = bartlett_spectrum(R)
    peaks = find_doa_peaks(th, P, 2)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    axs[0].plot(np.rad2deg(th), P, label="MUSIC")
    axs[0].plot(np.rad2deg(th), B, label="Bartlett (beamformer)")
    for a in [-20, 35]:
        axs[0].axvline(a, color="k", ls=":", lw=0.8)
    axs[0].set(xlabel="angle (deg)", ylabel="dB", ylim=(-40, 1), title=f"Step 1.38: peaks at {peaks.round(2)} deg")
    axs[0].legend(fontsize=7)
    axs[1].semilogy(np.arange(1, M + 1), w, "o-")
    axs[1].set(xlabel="eigenvalue index", ylabel="eigenvalue", title="the knee: 2 signal, 1 noise")
    return fig, dict(peaks_deg=peaks.tolist(), mdl=mdl_order(w, 500), aic=aic_order(w, 500), eigenvalues=w.tolist())


def _rmse_two(angles, snr, T, trials, rng, M_=M):
    errs = []
    for _ in range(trials):
        X, _ = ula_snapshots(angles, M_, T, snr, rng)
        th, P = music_spectrum(sample_covariance(X), n_sources=2)
        pk = find_doa_peaks(th, P, 2, min_prominence_db=0.01)
        if pk.size < 2:
            pk = np.array([pk[0], pk[0]]) if pk.size else np.array([0.0, 0.0])
        errs.append((pk - np.sort(angles)) ** 2)
    return float(np.sqrt(np.mean(errs)))


def _p_resolve(sep, snr, T, trials, rng, method="music", M_=M, coherent=False, smooth=None):
    ok = 0
    for _ in range(trials):
        X, _ = ula_snapshots([-sep / 2, sep / 2], M_, T, snr, rng, coherent=coherent)
        R = sample_covariance(X)
        if smooth is not None:
            R = spatial_smooth(R, smooth[0], forward_backward=smooth[1])
        th, P = (music_spectrum(R, n_sources=2) if method == "music" else bartlett_spectrum(R))
        ok += resolved(th, P, [-sep / 2, sep / 2])
    return ok / trials


def step_1_39_characterise(seed: int = 1, trials: int = 60):
    """SNR sweep, snapshot sweep, and the resolution limit vs the 36.2 deg beamwidth."""
    rng = np.random.default_rng(seed)
    snrs = np.arange(-5, 31, 5)
    snr_err = [_rmse_two([-20, 35], s, 200, trials, rng) for s in snrs]
    Ts = [3, 5, 10, 20, 50, 100, 300, 1000]
    t_err = [_rmse_two([-20, 35], 10, T, trials, rng) for T in Ts]
    seps = np.array([4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50])
    p_music = [_p_resolve(s, 20, 500, trials, rng, "music") for s in seps]
    p_bart = [_p_resolve(s, 20, 500, trials, rng, "bartlett") for s in seps]

    def threshold(p):
        p = np.asarray(p)
        idx = np.where(p >= 0.5)[0]
        return float(seps[idx[0]]) if idx.size else float("nan")

    fig, axs = plt.subplots(1, 3, figsize=(14, 3.2))
    axs[0].semilogy(snrs, snr_err, "o-"); axs[0].set(xlabel="SNR (dB)", ylabel="RMS angle error (deg)", title="SNR sweep (T = 200)")
    axs[1].loglog(Ts, t_err, "o-"); axs[1].axvline(M, color="k", ls=":", lw=0.8)
    axs[1].set(xlabel="snapshots T", ylabel="RMS angle error (deg)", title="snapshot sweep (SNR 10 dB)")
    axs[2].plot(seps, p_music, "o-", label="MUSIC"); axs[2].plot(seps, p_bart, "s-", label="Bartlett")
    axs[2].axvline(half_power_beamwidth_deg(M), color="k", ls=":", lw=0.8, label="36.2 deg beamwidth")
    axs[2].set(xlabel="source separation (deg)", ylabel="P(resolved)", title="resolution, SNR 20 dB, T 500")
    axs[2].legend(fontsize=7)
    fig.suptitle("Step 1.39: characterising MUSIC (M = 3, d = lambda/2)")
    return fig, dict(snr_db=snrs.tolist(), rmse_vs_snr=snr_err, T=Ts, rmse_vs_T=t_err, separations=seps.tolist(),
                     p_music=p_music, p_bartlett=p_bart, music_threshold_deg=threshold(p_music),
                     bartlett_threshold_deg=threshold(p_bart), beamwidth_deg=half_power_beamwidth_deg(M))


def step_1_40_1_41_coherent(seed: int = 2):
    """Break MUSIC with coherent sources, then repair it with smoothing."""
    rng = np.random.default_rng(seed)
    ang = [-20, 35]
    Xi, _ = ula_snapshots(ang, M, 500, 20, rng)
    Xc, _ = ula_snapshots(ang, M, 500, 20, rng, coherent=True)
    Rc = sample_covariance(Xc)
    cases = {
        "uncorrelated": sample_covariance(Xi),
        "coherent (s2 = 0.8 e^{j1.1} s1)": Rc,
        "coherent + forward-backward (M=3)": spatial_smooth(Rc, 3, forward_backward=True),
    }
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.4))
    peaks = {}
    for name, R in cases.items():
        th, P = music_spectrum(R, n_sources=2)
        peaks[name] = find_doa_peaks(th, P, 2).tolist()
        axs[0].plot(np.rad2deg(th), P, label=name)
    for a in ang:
        axs[0].axvline(a, color="k", ls=":", lw=0.8)
    axs[0].set(xlabel="deg", ylabel="dB", ylim=(-40, 1), title="Steps 1.40-1.41: M = 3")
    axs[0].legend(fontsize=7)
    rank_coh = int(np.sum(np.linalg.eigvalsh(Rc) > 10 * np.linalg.eigvalsh(Rc).min()))

    # Aperture traded away: an M = 6 array, where forward-only subarray smoothing is possible.
    M6, trials = 6, 60
    seps = np.array([4, 6, 8, 10, 12, 15, 20, 25, 30])
    curves = {
        "uncorrelated, no smoothing (aperture 6)": dict(coherent=False, smooth=None),
        "coherent, no smoothing": dict(coherent=True, smooth=None),
        "coherent, forward smoothing m=4 (aperture 4)": dict(coherent=True, smooth=(4, False)),
        "coherent, forward-backward m=5 (aperture 5)": dict(coherent=True, smooth=(5, True)),
    }
    thresholds = {}
    for name, kw in curves.items():
        p = [_p_resolve(s, 20, 500, trials, rng, "music", M_=M6, **kw) for s in seps]
        axs[1].plot(seps, p, "o-", ms=3, label=name)
        idx = np.where(np.asarray(p) >= 0.5)[0]
        thresholds[name] = float(seps[idx[0]]) if idx.size else float("nan")
    axs[1].set(xlabel="separation (deg)", ylabel="P(resolved)", title="aperture traded for decorrelation (M = 6)")
    axs[1].legend(fontsize=6)
    return fig, dict(peaks=peaks, coherent_signal_rank=rank_coh, m6_resolution_threshold_deg=thresholds)


def step_1_42_real(n_instances: int = 200):
    """MUSIC on the real three-antenna CSI inside SignFi (needs the dataset)."""
    if not signfi_path("lab_276_dl").exists():
        return None, dict(status="PENDING: SignFi not downloaded (docs/datasets.md)")
    d = load_signfi()
    peaks = []
    for i in range(min(n_instances, d.csi.shape[0])):
        X = d.csi[i].astype(complex).transpose(2, 0, 1).reshape(3, -1)   # snapshots = packets x subcarriers
        R = spatial_smooth(sample_covariance(X), 3, forward_backward=True)
        th, P = music_spectrum(R, n_sources=1)
        peaks.append(find_doa_peaks(th, P, 1)[0])
    peaks = np.array(peaks)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(peaks, bins=60)
    ax.set(xlabel="dominant AoA (deg, uncalibrated)", ylabel="instances", title="Step 1.42: MUSIC on real SignFi CSI")
    return fig, dict(instances=int(peaks.size), median_deg=float(np.median(peaks)), iqr_deg=float(np.subtract(*np.percentile(peaks, [75, 25]))),
                     note="Intel 5300 RF chains have unknown per-antenna phase offsets: absolute AoA is biased until calibrated")


def run_all():
    banner("Block G -- MUSIC (Steps 1.35-1.42)")
    m = {}
    for name, fn, fig_name in [("1.35", step_1_35_steering_vector, "step_1_35_aliasing"),
                               ("1.36-1.38", step_1_36_1_38_basic, "step_1_38_music_basic"),
                               ("1.39", step_1_39_characterise, "step_1_39_characterisation"),
                               ("1.40-1.41", step_1_40_1_41_coherent, "step_1_40_1_41_coherent_smoothing"),
                               ("1.42", step_1_42_real, "step_1_42_real_signfi")]:
        fig, m[name] = fn()
        if fig is not None:
            save(fig, BLOCK, fig_name)
        print(f"Step {name}: {m[name]}")
    b, c, r = m["1.36-1.38"], m["1.39"], m["1.40-1.41"]
    thr = "; ".join(f"{k}: {v:g} deg" for k, v in r["m6_resolution_threshold_deg"].items())
    md = f"""
## Block G -- MUSIC

| Check | Result |
|---|---|
| Phase step between elements at 30 deg, d = lambda/2 | {m['1.35']['phase_step_rad']:.4f} rad (theory {m['1.35']['expected']:.4f}) |
| Aliasing: max diff a(30) vs a(-30) at d = lambda / d = lambda/2 | {m['1.35']['alias_diff_d_lambda']:.1e} (identical!) / {m['1.35']['alias_diff_d_half']:.2f} |
| Half-power beamwidth, M = 3 | {m['1.35']['hpbw_m3_deg']:.1f} deg |
| Sources at -20 / +35 deg, 20 dB, T = 500: MUSIC peaks | {b['peaks_deg']} |
| Source count: MDL / AIC | {b['mdl']} / {b['aic']} (true 2) |
| RMS error at -5 / 10 / 30 dB SNR (T = 200) | {c['rmse_vs_snr'][0]:.2f} / {c['rmse_vs_snr'][3]:.2f} / {c['rmse_vs_snr'][-1]:.3f} deg |
| 50 % resolution separation: MUSIC vs Bartlett (beamwidth {c['beamwidth_deg']:.1f} deg) | {c['music_threshold_deg']:g} deg vs {c['bartlett_threshold_deg']:g} deg |
| Coherent sources: rank of signal part / MUSIC peaks | {r['coherent_signal_rank']} / {r['peaks']['coherent (s2 = 0.8 e^{j1.1} s1)']} |
| Coherent + forward-backward (M = 3) peaks | {r['peaks']['coherent + forward-backward (M=3)']} |
| M = 6 resolution thresholds (aperture traded) | {thr} |
| Step 1.42 real three-antenna CSI | {m['1.42'].get('status', f"{m['1.42'].get('instances')} instances, median {m['1.42'].get('median_deg', 0):.1f} deg (uncalibrated)")} |
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
