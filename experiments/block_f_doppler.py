"""Block F -- Doppler, time-frequency analysis and activity recognition (Chapter 11, Steps 1.28-1.34).

Checkpoint F: an activity classifier with an HONEST in-domain versus cross-domain
gap, all five splits reported as one table, leaky split labelled as such.

The classification steps run on the synthetic domain-structured dataset in
wifi_sensing.sim.activity (clearly labelled as simulation). Step 1.31 and the
Widar3.0 version of Steps 1.33-1.34 run when Widar3.0 is in <data_dir>/widar3/.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft as scipy_stft

from wifi_sensing.constants import INTEL5300_SUBCARRIERS_20MHZ, SUBCARRIER_SPACING
from wifi_sensing.features import (FEATURE_NAMES, deflection_snr, dfs_pipeline, dfs_profile, dfs_similarity,
                                   doppler_from_path, extract_features, ridge_frequency, spectrogram, stft,
                                   window_frames)
from wifi_sensing.features.activity_features import noise_floor_estimate
from wifi_sensing.io import find_widar_files, load_widar_csi, load_widar_dfs
from wifi_sensing.models import MODELS, evaluate_all_splits, results_table_markdown
from wifi_sensing.sim import activity
from wifi_sensing.sim.array_sim import geometry_csi_multi, ula_positions
from wifi_sensing.sim.impairments import add_csi_noise, add_impairments, irregular_timestamps

from .common import banner, save, write_metrics

BLOCK = "block_f_doppler"


# --- Steps 1.28-1.30 --------------------------------------------------------

def step_1_28_stft(seed: int = 0):
    """Our STFT vs scipy.signal.stft, and the time/frequency resolution trade-off."""
    rng = np.random.default_rng(seed)
    fs = 200.0
    t = np.arange(2000) / fs
    chirp = np.exp(2j * np.pi * (5 * t + 3 * t**2)) + 0.1 * (rng.standard_normal(t.size) + 1j * rng.standard_normal(t.size))
    f1, t1, Z1 = stft(chirp, fs, nperseg=128, noverlap=96)
    f2, t2, Z2 = scipy_stft(chirp, fs, nperseg=128, noverlap=96, boundary=None, padded=False, return_onesided=False)
    Z2 = np.fft.fftshift(Z2, axes=0)
    max_diff = float(np.max(np.abs(Z1 - Z2)))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True)
    for ax, w in zip(axs, [0.16, 0.64, 2.56]):
        f, tt, S = spectrogram(chirp, fs, window_s=w, overlap=0.9)
        ax.pcolormesh(tt, f, 10 * np.log10(S + 1e-12), shading="auto", vmin=-50, vmax=0)
        ax.set(xlabel="s", title=f"window {w:g} s: df = {fs / round(w * fs):.2f} Hz")
    axs[0].set_ylabel("Hz")
    fig.suptitle("Step 1.28: the resolution trade-off on a chirp (5 -> 65 Hz)")
    return fig, dict(max_abs_diff_vs_scipy=max_diff)


def simulated_walk(seed: int = 1, fs: float = 400.0, duration: float = 8.0):
    """3-antenna CSI of a person walking back and forth perpendicular to the link, with
    shared clock impairments, noise and irregular timing. Returns csi, t, ground-truth Doppler."""
    rng = np.random.default_rng(seed)
    fc = activity.FC
    t = irregular_timestamps(int(duration * fs), fs, rng, jitter_frac=0.3, drop_prob=0.03)
    p_tx, rx_c = np.array([0.0, 0.0]), np.array([4.0, 0.0])
    rx = ula_positions(rx_c, 3, activity.LAM / 2)
    y = 1.6 + 1.0 * np.sin(2 * np.pi * t / duration)                  # 2 m excursion, peak 0.8 m/s
    torso = np.stack([np.full_like(t, 2.0), y], 1)
    subs = fc + INTEL5300_SUBCARRIERS_20MHZ * SUBCARRIER_SPACING
    walls = [(np.array([1.0, 4.0]), 0.3), (np.array([5.0, -2.0]), 0.25j)]
    H = geometry_csi_multi(p_tx, rx, subs, walls, [(torso, 2.0)])
    H = add_impairments(add_csi_noise(H, 25.0, rng), rng, subcarrier_idx=INTEL5300_SUBCARRIERS_20MHZ)
    d = np.linalg.norm(torso - p_tx, axis=1) + np.linalg.norm(torso - rx[1], axis=1)
    tu = np.arange(t[0], t[-1], 1 / fs)
    fd = doppler_from_path(np.interp(tu, t, d), fs, activity.LAM)
    return H, t, tu, fd


def step_1_29_doppler_pipeline():
    """Sanitise -> resample -> Hampel -> band-pass -> STFT per subcarrier -> average. Track the truth."""
    fs = 400.0
    H, t, tu, fd = simulated_walk(fs=fs)
    f, tt, S = dfs_pipeline(H, t, fs, band=(2.0, 80.0), nperseg=256, noverlap=240, fmax=80, method="ratio")
    ridge = ridge_frequency(f, S, exclude_dc_hz=2.0)
    truth = np.interp(tt + tu[0], tu, fd)
    moving = np.abs(truth) > 4
    err = np.abs(ridge - truth)[moving]
    sign_ok = float(np.mean(np.sign(ridge[moving]) == np.sign(truth[moving])))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.pcolormesh(tt, f, 10 * np.log10(S / S.max() + 1e-9), shading="auto", vmin=-35, vmax=0)
    ax.plot(tt, truth, "w--", lw=1, label="ground truth -(1/lambda) dd/dt")
    ax.set(xlabel="s", ylabel="Doppler (Hz)", title="Step 1.29: DFS from CSI ratio, averaged over 30 subcarriers")
    ax.legend(loc="upper right", fontsize=7)
    return fig, dict(median_abs_err_hz=float(np.median(err)), p90_abs_err_hz=float(np.percentile(err, 90)),
                     sign_agreement=sign_ok, freq_resolution_hz=float(f[1] - f[0]))


def step_1_30_averaging_gain(n_trials: int = 20, seed: int = 2):
    """Averaging K power spectrograms: detection SNR should grow as sqrt(K)."""
    rng = np.random.default_rng(seed)
    fs, T, f0 = 200.0, 2000, 20.0
    t = np.arange(T) / fs
    Ks = [1, 2, 4, 8, 16, 30]
    snrs = {K: [] for K in Ks}
    for _ in range(n_trials):
        phases = rng.uniform(0, 2 * np.pi, 30)
        X = 0.3 * np.exp(1j * (2 * np.pi * f0 * t[:, None] + phases[None, :]))
        X = X + (rng.standard_normal((T, 30)) + 1j * rng.standard_normal((T, 30))) / np.sqrt(2)
        for K in Ks:
            f, _, S = dfs_profile(X[:, :K], fs, nperseg=128, noverlap=64, fmax=100)
            snrs[K].append(deflection_snr(f, S, (f0 - 1, f0 + 1), (40, 95)))
    mean = np.array([np.mean(snrs[K]) for K in Ks])
    slope = float(np.polyfit(np.log(Ks), np.log(mean), 1)[0])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.loglog(Ks, mean, "o-", label=f"measured (slope {slope:.2f})")
    ax.loglog(Ks, mean[0] * np.sqrt(Ks), "k--", label="sqrt(K)")
    ax.set(xlabel="subcarriers averaged K", ylabel="detection SNR", title="Step 1.30: averaging gain")
    ax.legend()
    return fig, dict(K=Ks, snr=mean.tolist(), loglog_slope=slope)


def step_1_31_widar_validation(max_files: int = 10):
    """Validate our DFS against Widar3.0's shipped DFS profiles (needs Widar3.0 raw CSI + DFS)."""
    dat = {p.stem: p for p in find_widar_files("dat")}
    dfs = {p.stem: p for p in find_widar_files("mat")}
    pairs = []
    for stem, p in dat.items():
        base = stem.rsplit("-r", 1)[0]
        if base in dfs:
            pairs.append((p, dfs[base], int(stem.rsplit("-r", 1)[1])))
    if not pairs:
        return None, dict(status="PENDING: needs Widar3.0 raw .dat and matching DFS .mat files in data_dir/widar3")
    sims = []
    for dat_path, dfs_path, rx in pairs[:max_files]:
        rec = load_widar_csi(dat_path)
        f, tt, S = dfs_pipeline(rec.csi, rec.timestamps, 1000.0, band=(2.0, 60.0), nperseg=256, noverlap=256 - 10,
                                fmax=60, method="conj")
        ref, freqs = load_widar_dfs(dfs_path)
        R = ref[rx - 1]
        t_ref = np.linspace(tt[0], tt[-1], R.shape[1])
        sims.append(dfs_similarity(f, tt, S, freqs, t_ref, R))
    return None, dict(pairs=len(sims), mean_similarity=float(np.mean(sims)), similarities=sims)


# --- Steps 1.32-1.34: the synthetic domain-structured dataset ------------------

def build_activity_features(seed: int = 0, window_s: float = 2.0, hop_s: float = 1.0, verbose: bool = True):
    """Simulate every recording, run the Doppler pipeline, cut windows, extract features."""
    X, y, groups = [], [], {k: [] for k in ["session", "user", "room", "orientation", "recording"]}
    t0 = time.time()
    for rec_id, r in enumerate(activity.generate_dataset(seed=seed)):
        f, tt, S = dfs_pipeline(r["csi"], r["t"], activity.FS, band=(2.0, 80.0), nperseg=128, noverlap=112,
                                fmax=80, method="ratio")
        floor = noise_floor_estimate(S[np.abs(f) >= 2.0])
        for mask in window_frames(tt, window_s, hop_s):
            X.append(extract_features(f, S[:, mask], noise_floor=floor))
            y.append(r["label"])
            groups["session"].append(r["session_id"]); groups["user"].append(r["user"])
            groups["room"].append(r["room"]); groups["orientation"].append(r["orientation"])
            groups["recording"].append(rec_id)
    if verbose:
        print(f"  simulated {rec_id + 1} recordings -> {len(y)} windows in {time.time() - t0:.1f} s")
    return np.array(X), np.array(y), {k: np.array(v) for k, v in groups.items()}


def step_1_32_example_spectrograms(seed: int = 3):
    """One DFS per activity (same user, room, orientation) -- what the features see."""
    rng = np.random.default_rng(seed)
    room, user = activity.make_rooms()[0], activity.USERS[1]
    fig, axs = plt.subplots(1, len(activity.ACTIVITIES), figsize=(16, 2.8), sharey=True)
    for ax, act in zip(axs, activity.ACTIVITIES):
        csi, t = activity.simulate_recording(act, room, user, 45, 0, rng)
        f, tt, S = dfs_pipeline(csi, t, activity.FS, band=(2.0, 80.0), nperseg=128, noverlap=112, fmax=80)
        ax.pcolormesh(tt, f, 10 * np.log10(S / S.max() + 1e-9), shading="auto", vmin=-30, vmax=0)
        ax.set(title=act, xlabel="s")
    axs[0].set_ylabel("Doppler (Hz)")
    fig.suptitle("Step 1.32: simulated DFS per activity (user 2, room 1, facing 45 deg)")
    return fig


def step_1_33_1_34_evaluate(X, y, groups):
    """Baselines (SVM, RF, majority) on all five splits, plus confusion matrices."""
    names = activity.ACTIVITIES
    tables, results = [], {}
    for model_name, factory in MODELS.items():
        res = evaluate_all_splits(factory, X, y, groups, names)
        results[model_name] = res
        tables.append(results_table_markdown(res, title=model_name))
    svm = results["SVM (RBF)"]
    fig, axs = plt.subplots(1, len(svm), figsize=(19, 3.6))
    for ax, r in zip(axs, svm):
        cm = r.confusion / np.maximum(r.confusion.sum(1, keepdims=True), 1)
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(names)), names, rotation=60, fontsize=6)
        ax.set_yticks(range(len(names)), names, fontsize=6)
        ax.set_title(f"{r.name}\n{100 * r.acc_mean:.1f} %", fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=5,
                        color="w" if cm[i, j] > 0.5 else "k")
    fig.suptitle("Step 1.33: SVM confusion matrices per split (SIMULATED dataset)")
    return fig, results, "\n\n".join(tables)


def run_all():
    banner("Block F -- Doppler and classification (Steps 1.28-1.34)")
    m = {}
    fig, m["1.28"] = step_1_28_stft(); save(fig, BLOCK, "step_1_28_stft_tradeoff")
    fig, m["1.29"] = step_1_29_doppler_pipeline(); save(fig, BLOCK, "step_1_29_dfs_walk")
    fig, m["1.30"] = step_1_30_averaging_gain(); save(fig, BLOCK, "step_1_30_averaging_gain")
    _, m["1.31"] = step_1_31_widar_validation()
    save(step_1_32_example_spectrograms(), BLOCK, "step_1_32_activity_dfs")
    for k in ["1.28", "1.29", "1.30", "1.31"]:
        print(f"Step {k}: {m[k]}")
    X, y, groups = build_activity_features()
    fig, results, tables = step_1_33_1_34_evaluate(X, y, groups)
    save(fig, BLOCK, "step_1_33_confusion_svm")
    print(tables)
    m["dataset"] = dict(windows=int(len(y)), recordings=int(groups["recording"].max() + 1), features=len(FEATURE_NAMES),
                        classes=activity.ACTIVITIES)
    m["1.34"] = {mn: [dict(split=r.name, acc=r.acc_mean, acc_std=r.acc_std, f1=r.f1_mean, worst=r.worst_class,
                           worst_recall=r.worst_recall) for r in res] for mn, res in results.items()}
    svm = {r.name: r for r in results["SVM (RBF)"]}
    leaky = svm["Random over frames (leaky)"].acc_mean
    worst = min(svm.values(), key=lambda r: r.acc_mean)
    md = f"""
## Block F -- Doppler and activity recognition

### Doppler (simulation)

| Check | Result |
|---|---|
| Our STFT vs scipy.signal.stft, max abs difference | {m['1.28']['max_abs_diff_vs_scipy']:.1e} |
| Walk DFS ridge vs ground-truth Doppler: median / 90th pct error | {m['1.29']['median_abs_err_hz']:.2f} / {m['1.29']['p90_abs_err_hz']:.2f} Hz (bin {m['1.29']['freq_resolution_hz']:.2f} Hz) |
| Doppler sign agreement (CSI ratio keeps the sign) | {100 * m['1.29']['sign_agreement']:.0f} % |
| Averaging gain: log-log slope of detection SNR vs K | {m['1.30']['loglog_slope']:.2f} (theory 0.50) |
| Step 1.31 Widar3.0 DFS validation | {m['1.31'].get('status', f"mean similarity {m['1.31'].get('mean_similarity', float('nan')):.3f} over {m['1.31'].get('pairs')} pairs")} |

### Activity recognition -- SIMULATED dataset, not Widar3.0

{m['dataset']['recordings']} recordings ({len(activity.ACTIVITIES)} classes incl. empty room; 3 users x 3 rooms x
4 orientations x 2 sessions), {m['dataset']['windows']} windows of 2 s (1 s hop), {m['dataset']['features']}
handcrafted DFS features. Folds are mean +/- std.

{tables}

**The gap is the result:** SVM {100 * leaky:.1f} % on the leaky random-frame split vs
{100 * worst.acc_mean:.1f} % on {worst.name.lower()}.
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
