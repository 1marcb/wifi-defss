"""Block D -- denoising, static removal and filter design (Chapter 9, Steps 1.19-1.23).

Checkpoint D: a four-panel figure showing one subcarrier at each stage:
raw, Hampel-filtered, static-removed, band-passed.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter

from wifi_sensing.constants import wavelength
from wifi_sensing.features import (BANDS, bandpass, condition, frequency_response, hampel, highpass_remove_static,
                                   interpacket_intervals, mean_subtract, pca_remove_static, resample_uniform,
                                   settling_time)
from wifi_sensing.sim.geometry import breathing, csi_from_geometry, default_static_taps, fresnel_normal, subcarrier_freqs
from wifi_sensing.sim.impairments import add_csi_noise, inject_outliers, irregular_timestamps

from .common import banner, save, write_metrics

BLOCK = "block_d_conditioning"
FC = 5.8e9
P_TX, P_RX = np.array([0.0, 0.0]), np.array([4.0, 0.0])
SUBS = subcarrier_freqs(FC, 30, spacing=625e3)
FS_NOM = 50.0
DURATION = 180.0
RATE = 0.25


def breathing_recording(seed: int = 0):
    """180 s of breathing CSI: irregular timing, 1 % outliers, drifting static path, noise."""
    rng = np.random.default_rng(seed)
    t = irregular_timestamps(int(DURATION * FS_NOM), FS_NOM, rng, jitter_frac=0.4, drop_prob=0.05)
    chest0 = np.array([2.0, 1.14])
    chest = breathing(t, chest0, fresnel_normal(chest0, P_TX, P_RX), 5e-3, RATE)
    H = csi_from_geometry(chest, P_TX, P_RX, FC, SUBS, default_static_taps(P_TX, P_RX), refl_gain=0.5)
    drift = 1 + 0.03 * np.sin(2 * np.pi * t / 150.0)                  # slow static drift (temperature, furniture)
    H = H * drift[:, None]
    H = add_csi_noise(H, 40.0, rng)
    amp = inject_outliers(np.abs(H), rng, rate=0.01, scale=6.0)
    H = amp * np.exp(1j * np.angle(H))
    truth = (chest - chest0) @ fresnel_normal(chest0, P_TX, P_RX)       # true displacement, metres
    return H, t, truth


def step_1_19_resampling(seed: int = 1):
    """Irregular sampling smears a spectrum; resampling onto a uniform grid restores it."""
    rng = np.random.default_rng(seed)
    fs = 100.0
    t = irregular_timestamps(2000, fs, rng, jitter_frac=0.4, drop_prob=0.05)
    f0 = 17.0                                                          # a 1 m/s path-rate Doppler at 5 GHz
    x = np.exp(2j * np.pi * f0 * t)
    naive = np.fft.fftshift(np.abs(np.fft.fft(x * np.hanning(x.size))))
    fn = np.fft.fftshift(np.fft.fftfreq(x.size, 1 / fs))
    xu, tu = resample_uniform(x, t, fs)
    good = np.fft.fftshift(np.abs(np.fft.fft(xu * np.hanning(xu.size))))
    fg = np.fft.fftshift(np.fft.fftfreq(xu.size, 1 / fs))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    axs[0].hist(1000 * interpacket_intervals(t), bins=60)
    axs[0].set(xlabel="inter-packet interval (ms)", ylabel="count", title="irregular arrivals (nominal 10 ms)")
    axs[1].plot(fn, 20 * np.log10(naive / naive.max()), lw=0.8, label="FFT assuming uniform timing")
    axs[1].plot(fg, 20 * np.log10(good / good.max()), lw=0.8, label="after resample_uniform")
    axs[1].set(xlim=(0, 40), ylim=(-60, 3), xlabel="Hz", ylabel="dB", title="Step 1.19: a 17 Hz tone")
    axs[1].legend(fontsize=7)
    peak_naive = float(fn[np.argmax(naive)])
    peak_good = float(fg[np.argmax(good)])
    return fig, dict(true_hz=f0, peak_naive_hz=peak_naive, peak_resampled_hz=peak_good)


def step_1_20_hampel(seed: int = 2):
    """Hampel replaces only outliers; a plain median filter smears the signal too."""
    rng = np.random.default_rng(seed)
    n = 2000
    tt = np.arange(n) / 50.0
    clean = np.sin(2 * np.pi * 0.25 * tt) + 0.3 * np.sin(2 * np.pi * 3.0 * tt)
    noisy = clean + 0.05 * rng.standard_normal(n)
    mask = rng.random(n) < 0.02
    dirty = noisy + mask * rng.choice([-1, 1], n) * 3.0
    out, flagged = hampel(dirty[:, None], window=11, n_sigma=3.0)
    med = median_filter(dirty, size=11, mode="nearest")
    rmse = lambda a: float(np.sqrt(np.mean((a - noisy) ** 2)))  # noqa: E731
    fig, ax = plt.subplots(figsize=(9, 3))
    sl = slice(0, 400)
    ax.plot(tt[sl], dirty[sl], "lightgray", lw=0.8, label="with outliers")
    ax.plot(tt[sl], med[sl], "C1", lw=1, label="median filter (smears the 3 Hz component)")
    ax.plot(tt[sl], out[sl, 0], "C0", lw=1, label="Hampel (replaces outliers only)")
    ax.set(xlabel="s", title="Step 1.20: Hampel filter, window 11, n_sigma 3")
    ax.legend(fontsize=7)
    tp = int(np.sum(flagged[:, 0] & mask))
    return fig, dict(outliers=int(mask.sum()), detected=tp, false_alarms=int(np.sum(flagged[:, 0] & ~mask)),
                     rmse_dirty=rmse(dirty), rmse_median=rmse(med), rmse_hampel=rmse(out[:, 0]))


def step_1_21_static_removal():
    """Mean subtraction vs PCA vs high-pass on the same breathing recording."""
    H, t, truth = breathing_recording()
    Hu, tu = resample_uniform(H, t, FS_NOM)
    amp, _ = hampel(np.abs(Hu))
    truth_u = np.interp(tu, t, truth)
    meth = {"mean subtraction": mean_subtract(amp),
            "PCA (drop 1)": pca_remove_static(amp, n_drop=1),
            "high-pass 0.1 Hz": highpass_remove_static(amp, FS_NOM, 0.1)}
    _, sv = pca_remove_static(amp, n_drop=1, return_sv=True)

    def score(x):  # |corr| of the best subcarrier with the true displacement, after removing slow drift
        xb = bandpass(x, FS_NOM, 0.15, 0.5)
        sl = slice(int(30 * FS_NOM), -int(30 * FS_NOM))
        c = [abs(np.corrcoef(xb[sl, k], truth_u[sl])[0, 1]) for k in range(x.shape[1])]
        return float(np.max(c)), float(np.mean(np.abs(x[:, :].mean(0))))
    res = {k: score(v) for k, v in meth.items()}
    drift_left = {k: float(np.std(bandpass(v, FS_NOM, 0.002, 0.05, order=2)[:, 15])) for k, v in meth.items()}

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    axs[0].semilogy(sv[:10] / sv[0], "o-")
    axs[0].set(xlabel="component", ylabel="singular value / first", title="look for the knee before choosing n_drop")
    for k, v in meth.items():
        axs[1].plot(tu, v[:, 15], lw=0.7, label=k)
    axs[1].set(xlabel="s", ylabel="amplitude (subcarrier 15)", title="Step 1.21: three static-removal methods")
    axs[1].legend(fontsize=7)
    return fig, {k: dict(best_corr_with_truth=res[k][0], residual_slow_drift=drift_left[k]) for k in meth}


def step_1_22_filter_design():
    """Design the Table 9.1 Butterworth band-passes and PLOT EACH RESPONSE before using it."""
    fs_for = {"respiration": 10.0, "heart_rate": 10.0, "gross_motion": 400.0, "fine_gesture": 200.0}
    fig, axs = plt.subplots(1, 4, figsize=(15, 3))
    out = {}
    for ax, (name, spec) in zip(axs, BANDS.items()):
        lo, hi = spec["band"]
        w, mag = frequency_response(fs_for[name], lo, hi, spec["order"])
        ax.semilogx(w[1:], mag[1:])
        ax.axvline(lo, color="k", ls=":", lw=0.8); ax.axvline(hi, color="k", ls=":", lw=0.8)
        ax.set(ylim=(-60, 3), xlabel="Hz", ylabel="dB", title=f"{name}: {lo}-{hi} Hz @ fs={fs_for[name]:g}")
        at = lambda f: float(np.interp(f, w, mag))  # noqa: E731
        out[name] = dict(gain_at_low_db=at(lo), gain_at_high_db=at(hi), gain_mid_db=at(np.sqrt(lo * hi)),
                         settling_s=settling_time(lo))
    fig.suptitle("Step 1.22: zero-phase Butterworth band-passes (sosfiltfilt doubles the dB response)")
    return fig, out


def step_1_23_chain():
    """The full chain on one recording -> Checkpoint D four-panel figure + breathing rate."""
    H, t, truth = breathing_recording()
    st = condition(H, t, fs_target=FS_NOM, band=BANDS["respiration"]["band"], return_stages=True)
    k = int(np.argmax(np.var(st.bandpassed, axis=0)))
    fig, axs = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    for ax, (lab, x) in zip(axs, [("1. raw |CSI| (resampled)", st.raw), ("2. Hampel-filtered", st.hampel),
                                  ("3. static removed (PCA)", st.static_removed), ("4. band-passed 0.15-0.5 Hz", st.bandpassed)]):
        ax.plot(st.t, x[:, k], lw=0.7)
        ax.set(ylabel="amplitude", title=lab)
    axs[0].plot(st.t[st.outliers[:, k]], st.raw[st.outliers[:, k], k], "rx", ms=4, label="flagged outliers")
    axs[0].legend(fontsize=7)
    axs[-1].set_xlabel("time (s)")
    fig.suptitle(f"Checkpoint D: subcarrier {k} through the conditioning chain")
    sl = slice(int(30 * FS_NOM), -int(30 * FS_NOM))
    x = st.bandpassed[sl, k]
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    f = np.fft.rfftfreq(x.size, 1 / FS_NOM)
    rate = float(f[np.argmax(spec)])
    out = condition(H, t, fs_target=FS_NOM, band=BANDS["respiration"]["band"], fs_out=10.0)
    return fig, dict(subcarrier=k, recovered_rate_hz=rate, true_rate_hz=RATE, outliers_flagged=int(st.outliers.sum()),
                     decimated_shape=list(out.shape))


def run_all():
    banner("Block D -- conditioning and filtering (Steps 1.19-1.23)")
    m = {}
    for name, fn, fig_name in [("1.19", step_1_19_resampling, "step_1_19_resampling"),
                               ("1.20", step_1_20_hampel, "step_1_20_hampel"),
                               ("1.21", step_1_21_static_removal, "step_1_21_static_removal"),
                               ("1.22", step_1_22_filter_design, "step_1_22_filter_responses"),
                               ("1.23", step_1_23_chain, "checkpoint_d_four_panel")]:
        fig, m[name] = fn()
        save(fig, BLOCK, fig_name)
        print(f"Step {name}: {m[name]}")
    h, s = m["1.20"], m["1.21"]
    md = f"""
## Block D -- conditioning (simulation)

| Check | Result |
|---|---|
| 17 Hz tone, irregular timing: FFT peak naive / after resampling | {m['1.19']['peak_naive_hz']:.2f} Hz / {m['1.19']['peak_resampled_hz']:.2f} Hz |
| Hampel: outliers detected / injected (false alarms) | {h['detected']} / {h['outliers']} ({h['false_alarms']}) |
| RMSE vs outlier-free signal: dirty / median filter / Hampel | {h['rmse_dirty']:.3f} / {h['rmse_median']:.3f} / {h['rmse_hampel']:.3f} |
| Static removal, best-subcarrier abs corr with true chest motion: mean / PCA / high-pass | {s['mean subtraction']['best_corr_with_truth']:.3f} / {s['PCA (drop 1)']['best_corr_with_truth']:.3f} / {s['high-pass 0.1 Hz']['best_corr_with_truth']:.3f} |
| Residual slow drift (std, 0.002-0.05 Hz): mean / PCA / high-pass | {s['mean subtraction']['residual_slow_drift']:.2e} / {s['PCA (drop 1)']['residual_slow_drift']:.2e} / {s['high-pass 0.1 Hz']['residual_slow_drift']:.2e} |
| Respiration band-pass settling time (10 periods of 0.15 Hz) | {m['1.22']['respiration']['settling_s']:.0f} s |
| Full chain: breathing rate recovered | {m['1.23']['recovered_rate_hz']:.3f} Hz (true {RATE}) |
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
