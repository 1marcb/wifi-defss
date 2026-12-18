"""Block H -- SpotFi joint angle and delay estimation (Chapter 13, Steps 1.43-1.47).

Checkpoint H: a 2D angle-delay heatmap computed from REAL Intel 5300 CSI
(SignFi is Intel 5300 CSI, 3 antennas x 30 subcarriers). The synthetic steps
validate the implementation first, exactly as the book prescribes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from wifi_sensing.array import (cluster_peaks, direct_path_likelihood, find_doa_peaks, find_peaks_2d, mdl_order,
                                forward_backward_average, joint_steering_vector, music_spectrum, sample_covariance,
                                spotfi_music, spotfi_smoothed_matrix)
from wifi_sensing.io import load_signfi, signfi_path
from wifi_sensing.sanitize import sanitize_linear_multi
from wifi_sensing.sim.array_sim import spotfi_csi, spotfi_packets

from .common import banner, save, write_metrics

BLOCK = "block_h_spotfi"
DF = 1.25e6                                   # Intel 5300 at 40 MHz: reported tones every 4 x 312.5 kHz
THETAS = np.deg2rad(np.linspace(-90, 90, 181))
TAUS = np.arange(0, 201) * 1e-9               # 0-200 ns at 1 ns (Section 13.9)


def step_1_43_kronecker_check():
    """Single synthetic path: the 2D peak must land on (theta, tau). Catches Kronecker-order bugs."""
    H = spotfi_csi([25.0], [70e-9], [1.0], df=DF)
    P, _ = spotfi_music(H, TAUS, THETAS, n_paths=1, df=DF)
    i, j = np.unravel_index(np.argmax(P), P.shape)
    a = joint_steering_vector(np.deg2rad(25), 70e-9, 2, 15, df=DF)
    col = spotfi_smoothed_matrix(H)[:, 0]
    return dict(peak_theta_deg=float(np.rad2deg(THETAS[i])), peak_tau_ns=float(TAUS[j] * 1e9),
                kron_matches_block=bool(np.allclose(col / col[0], a)))


def step_1_44_1_45_heatmap(seed: int = 0):
    """Smoothed CSI matrix shape (30 x 32, not 30 x 30) and the 2D MUSIC heatmap for three paths."""
    rng = np.random.default_rng(seed)
    truth = dict(angles=[-30.0, 15.0, 45.0], delays=[20e-9, 65e-9, 120e-9], gains=[1.0, 0.7 * np.exp(1j * 1.0), 0.5 * np.exp(-1j * 2.0)])
    H = spotfi_packets(truth["angles"], truth["delays"], truth["gains"], 1, 25.0, rng, df=DF, gain_jitter=0.0)[0]
    X = spotfi_smoothed_matrix(H)
    P, L = spotfi_music(H, TAUS, THETAS, n_paths=3, df=DF)
    pk = find_peaks_2d(P, THETAS, TAUS, n_peaks=3)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.pcolormesh(TAUS * 1e9, np.rad2deg(THETAS), P, shading="auto", vmin=-30, vmax=0)
    ax.plot(np.array(truth["delays"]) * 1e9, truth["angles"], "wx", ms=10, mew=2, label="true paths")
    ax.set(xlabel="time of flight (ns)", ylabel="angle of arrival (deg)", title="Step 1.45: SpotFi 2D MUSIC, 3 synthetic paths")
    ax.legend(loc="lower right", fontsize=7)
    fig.colorbar(im, ax=ax, label="dB")
    return fig, dict(smoothed_shape=list(X.shape), peaks=pk[:, :2].round(1).tolist(),
                     truth=[[a, d * 1e9] for a, d in zip(truth["angles"], truth["delays"])])


def _one_d(H, kind):
    """1D MUSIC across antennas (angle only) or across subcarriers (delay only), 2 sources."""
    if kind == "angle":
        R = forward_backward_average(sample_covariance(H))                       # (3, 3), subcarriers as snapshots
        th, P = music_spectrum(R, n_sources=2)
        return find_doa_peaks(th, P, 2, 0.5)
    X = np.stack([H[m, s:s + 15] for m in range(H.shape[0]) for s in range(16)], axis=1)   # (15, 48)
    R = forward_backward_average((X @ X.conj().T) / X.shape[1])
    w, V = np.linalg.eigh(R)
    En = V[:, :-2]
    A = np.exp(-2j * np.pi * DF * TAUS)[None, :] ** np.arange(15)[:, None]
    P = 1 / np.sum(np.abs(En.conj().T @ A) ** 2, axis=0)
    from scipy.signal import find_peaks
    idx, _ = find_peaks(10 * np.log10(P / P.max()), prominence=0.5)
    return np.sort(TAUS[idx[np.argsort(P[idx])[::-1][:2]]] * 1e9)


def step_1_46_ambiguity(seed: int = 1):
    """Same angle / different delays, then same delay / different angles: 1D fails, 2D separates.

    Finding: SpotFi's (15 subcarrier x 2 antenna) window separates the first case
    but NOT the second -- two paths at one delay span the whole 2-D antenna space.
    A (15 x 3) window with forward-backward averaging separates both.
    """
    rng = np.random.default_rng(seed)
    cases = [("same angle 20 deg, delays 30 & 90 ns", [20.0, 20.0], [30e-9, 90e-9], "angle", dict()),
             ("same delay 50 ns, angles -25 & 30 deg", [-25.0, 30.0], [50e-9, 50e-9], "delay", dict()),
             ("same delay, (15 x 3) window + forward-backward", [-25.0, 30.0], [50e-9, 50e-9], "delay",
              dict(n_ant_win=3, forward_backward=True))]
    fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
    out = {}
    H_same_delay = None
    for ax, (name, ang, dly, one_d, kw) in zip(axs, cases):
        if kw:                                   # reuse the same packet as the case before
            H = H_same_delay
        else:
            H = spotfi_packets(ang, dly, [1.0, 0.8 * np.exp(1j * 0.7)], 1, 25.0, rng, df=DF, gain_jitter=0.0)[0]
            H_same_delay = H
        P, _ = spotfi_music(H, TAUS, THETAS, n_paths=2, df=DF, **kw)
        pk = find_peaks_2d(P, THETAS, TAUS, n_peaks=2)
        ax.pcolormesh(TAUS * 1e9, np.rad2deg(THETAS), P, shading="auto", vmin=-30, vmax=0)
        ax.plot(np.array(dly) * 1e9, ang, "wx", ms=10, mew=2)
        ax.set(xlabel="ToF (ns)", ylabel="AoA (deg)", title=name, )
        ax.title.set_fontsize(8)
        oned = _one_d(H, one_d)
        out[name] = dict(two_d_peaks=pk[:, :2].round(1).tolist(), one_d_kind=one_d, one_d_peaks=np.round(oned, 1).tolist())
    fig.suptitle("Step 1.46: ambiguity resolution (x = true paths)")
    return fig, out


def step_1_47_direct_path(seed: int = 2, n_packets: int = 10):
    """Run 2D MUSIC over ten packets, cluster the peaks, score clusters with Equation (13.5).

    Packets carry a random per-packet timing offset; SpotFi's common-slope
    sanitisation (Eq. 8.7) removes it -- and with it the absolute delay, so
    delays become relative (may be negative). The direct path is the most stable
    and earliest cluster; here the strongest path is a REFLECTION, to show why
    'strongest peak = direct path' is wrong.
    """
    rng = np.random.default_rng(seed)
    ang, dly = [10.0, -35.0, 50.0], [25e-9, 70e-9, 130e-9]
    gains = [0.6, 1.0 * np.exp(1j * 0.9), 0.5 * np.exp(-1j * 1.7)]         # reflection 2 is the strongest
    packets = spotfi_packets(ang, dly, gains, n_packets, 22.0, rng, df=DF, sto_std_s=15e-9, gain_jitter=0.15,
                             angle_jitter_deg=[0.5, 4.0, 5.0], delay_jitter_s=[1e-9, 8e-9, 10e-9])
    taus = np.arange(-150, 151) * 1e-9
    peaks = []
    for H in packets:
        Hs = sanitize_linear_multi(H.T, subcarrier_idx=np.arange(H.shape[1])).T     # (M, N); slope removed
        P, _ = spotfi_music(Hs, taus, THETAS, n_paths=3, df=DF)
        peaks.append(find_peaks_2d(P, THETAS, taus, n_peaks=3))
    peaks = np.vstack(peaks)
    labels = cluster_peaks(peaks, n_clusters=5)
    clusters, best = direct_path_likelihood(peaks, labels)
    strongest = clusters[int(np.argmax([np.mean(peaks[labels == c["label"], 2]) for c in clusters]))]
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in clusters:
        sel = labels == c["label"]
        ax.scatter(peaks[sel, 1], peaks[sel, 0], s=18, label=f"cluster {c['label']}: L={c['likelihood']:.2f}")
    b = clusters[best]
    ax.scatter([b["tau"]], [b["theta"]], s=250, facecolors="none", edgecolors="k", lw=2, label="highest likelihood")
    ax.set(xlabel="relative ToF (ns, after sanitisation)", ylabel="AoA (deg)",
           title=f"Step 1.47: direct path at {b['theta']:.1f} deg (truth {ang[0]:.0f} deg)")
    ax.legend(fontsize=6)
    return fig, dict(direct_theta_deg=b["theta"], true_direct_deg=ang[0], earliest_cluster=bool(b["tau"] == min(c["tau"] for c in clusters)),
                     strongest_cluster_theta_deg=strongest["theta"],
                     clusters=[{k: round(v, 2) if isinstance(v, float) else v for k, v in c.items()} for c in clusters])


def _real_spotfi(H, taus, df, max_paths=4, n_ant_win=2, forward_backward=False):
    """One real packet (M, N): SpotFi common-slope sanitisation, MDL path count (capped), 2D MUSIC."""
    from wifi_sensing.constants import INTEL5300_SUBCARRIERS_20MHZ
    Hs = sanitize_linear_multi(H.T, subcarrier_idx=INTEL5300_SUBCARRIERS_20MHZ).T
    X = spotfi_smoothed_matrix(Hs, n_ant_win=n_ant_win)
    L = int(np.clip(mdl_order(np.linalg.eigvalsh(X @ X.conj().T / X.shape[1]), X.shape[1]), 1, max_paths))
    P, _ = spotfi_music(Hs, taus, THETAS, n_paths=L, df=df, n_ant_win=n_ant_win, forward_backward=forward_backward)
    return P, L


def _direct_path(csi, taus, df, n_packets, **kw):
    peaks = []
    for t in np.linspace(0, csi.shape[0] - 1, n_packets).astype(int):          # packets spread over the gesture
        P, L = _real_spotfi(csi[t].T, taus, df, **kw)
        peaks.append(find_peaks_2d(P, THETAS, taus, n_peaks=L))
    peaks = np.vstack(peaks)
    clusters, best = direct_path_likelihood(peaks, cluster_peaks(peaks, n_clusters=min(5, len(peaks))))
    return clusters[best]["theta"]


def step_real_heatmap(n_recordings: int = 20, n_packets: int = 10, seed: int = 0, show_receiver: int = 4):
    """Checkpoint H: SpotFi on REAL Intel 5300 CSI (Widar3.0 raw captures), all six receivers.

    Widar3.0 uses channel 165 (20 MHz): the 30 reported groups are every 2nd tone,
    so df ~ 625 kHz (the grouping is not perfectly uniform near DC; treated as uniform).
    Per receiver, the direct-path angle from Eq. 13.5 is compared with the MUSIC
    dominant angle (Step 1.42) on the same recordings -- two independent methods.
    Also compares the (15 x 3) + forward-backward window, which fixed the same-delay
    ambiguity in simulation (Step 1.46).
    """
    import warnings

    from wifi_sensing.io import find_widar_files, load_widar_csi, parse_widar_filename

    from .block_g_music import dominant_aoa
    files = find_widar_files("dat", date="20181128")
    if not files:
        return None, dict(status="PENDING: Widar3.0 raw Intel 5300 captures not downloaded (docs/datasets.md)")
    df = 625e3
    taus = np.arange(-150, 251, 2) * 1e-9
    stats, example = {}, None
    for rx in range(1, 7):
        fl = [f for f in files if parse_widar_filename(f.name).receiver == rx]
        pick = np.random.default_rng(seed + rx).choice(len(fl), min(n_recordings, len(fl)), replace=False)
        res = {"MUSIC (1.42)": [], "SpotFi 15x2": [], "SpotFi 15x3+FB": []}
        for i in pick:
            csi = load_widar_csi(fl[i]).csi
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res["MUSIC (1.42)"].append(dominant_aoa(csi)[0])
                res["SpotFi 15x2"].append(_direct_path(csi, taus, df, n_packets))
                res["SpotFi 15x3+FB"].append(_direct_path(csi, taus, df, n_packets, n_ant_win=3, forward_backward=True))
            if example is None and rx == show_receiver:
                example = (_real_spotfi(csi[0].T, taus, df), fl[i].name)
        stats[f"r{rx}"] = {k: dict(median=float(np.median(v)), iqr=float(np.subtract(*np.percentile(v, [75, 25]))))
                           for k, v in res.items()}
    (P, L), name = example
    fig, axs = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    im = axs[0].pcolormesh(taus * 1e9, np.rad2deg(THETAS), P, shading="auto", vmin=-30, vmax=0)
    axs[0].set(xlabel="relative ToF (ns, after sanitisation)", ylabel="AoA (deg, uncalibrated)",
               title=f"Checkpoint H: SpotFi (15x2) on real Intel 5300 CSI\n{name}, one packet, MDL paths = {L}")
    fig.colorbar(im, ax=axs[0], label="dB")
    for j, (meth, mk) in enumerate([("MUSIC (1.42)", "o"), ("SpotFi 15x2", "s"), ("SpotFi 15x3+FB", "^")]):
        med = [stats[f"r{r}"][meth]["median"] for r in range(1, 7)]
        iqr = [stats[f"r{r}"][meth]["iqr"] / 2 for r in range(1, 7)]
        axs[1].errorbar(np.arange(1, 7) + 0.15 * (j - 1), med, yerr=iqr, fmt=mk, capsize=3, label=meth)
    axs[1].set(xlabel="receiver", ylabel="dominant / direct-path AoA (deg)", ylim=(-95, 95),
               title=f"median +/- IQR/2 over {n_recordings} recordings per receiver")
    axs[1].legend(fontsize=7)
    agree = [r for r in stats if abs(stats[r]["SpotFi 15x2"]["median"] - stats[r]["MUSIC (1.42)"]["median"]) < 6
             and stats[r]["SpotFi 15x2"]["iqr"] < 10]
    return fig, dict(per_receiver=stats, recordings_per_receiver=n_recordings, spotfi_music_agree=agree,
                     example=name, example_mdl_paths=L)


def run_all():
    banner("Block H -- SpotFi (Steps 1.43-1.47)")
    m = {"1.43": step_1_43_kronecker_check()}
    print("Step 1.43:", m["1.43"])
    for name, fn, fig_name in [("1.44-1.45", step_1_44_1_45_heatmap, "step_1_45_heatmap"),
                               ("1.46", step_1_46_ambiguity, "step_1_46_ambiguity"),
                               ("1.47", step_1_47_direct_path, "step_1_47_direct_path"),
                               ("real", step_real_heatmap, "checkpoint_h_real_heatmap")]:
        fig, m[name] = fn()
        if fig is not None:
            save(fig, BLOCK, fig_name)
        print(f"Step {name}: {m[name]}")
    a, h, dp = m["1.43"], m["1.44-1.45"], m["1.47"]
    amb = "<br>".join(f"{k}: 1D ({v['one_d_kind']}) -> {v['one_d_peaks']}; 2D -> {v['two_d_peaks']}" for k, v in m["1.46"].items())
    real = m["real"]
    if "status" in real:
        real_md = f"**{real['status']}**"
    else:
        rows = "\n".join(
            f"| {r} | " + " | ".join(f"{v[k]['median']:+.1f} ({v[k]['iqr']:.0f})" for k in ("MUSIC (1.42)", "SpotFi 15x2", "SpotFi 15x3+FB"))
            + " |" for r, v in real["per_receiver"].items())
        real_md = f"""Real Intel 5300 CSI (Widar3.0 20181128), {real['recordings_per_receiver']} recordings per receiver, angle in deg as
median (IQR). Uncalibrated: RF-chain phase offsets bias every column alike.

| Receiver | MUSIC dominant AoA | SpotFi direct path (15 x 2, as published) | SpotFi direct path (15 x 3 + FB) |
|---|---|---|---|
{rows}

SpotFi (15 x 2) and MUSIC agree (within 6 deg, IQR < 10 deg) on receivers {', '.join(real['spotfi_music_agree']) or 'none'}.
The (15 x 3) + forward-backward window that fixed the same-delay ambiguity in simulation does not transfer: forward-backward
averaging assumes a conjugate-symmetric array, which uncalibrated RF-chain offsets break."""
    md = f"""
## Block H -- SpotFi

| Check | Result |
|---|---|
| Single path at (25 deg, 70 ns): 2D peak | ({a['peak_theta_deg']:.0f} deg, {a['peak_tau_ns']:.0f} ns); smoothed column == kron(a_ant, a_sub): {a['kron_matches_block']} |
| Smoothed CSI matrix shape | {h['smoothed_shape']} (not 30 x 30) |
| Three paths, truth (deg, ns) {h['truth']} | 2D peaks {h['peaks']} |
| Ambiguity resolution | {amb} |
| Direct path via clustering + likelihood (strongest path is a reflection at {dp['strongest_cluster_theta_deg']:.1f} deg) | chosen {dp['direct_theta_deg']:.1f} deg (truth {dp['true_direct_deg']:.0f} deg); earliest cluster: {dp['earliest_cluster']} |

### Checkpoint H -- real data

{real_md}
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
