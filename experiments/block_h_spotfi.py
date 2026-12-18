"""Block H -- SpotFi joint angle and delay estimation (Chapter 13, Steps 1.43-1.47).

Checkpoint H: a 2D angle-delay heatmap computed from REAL Intel 5300 CSI
(SignFi is Intel 5300 CSI, 3 antennas x 30 subcarriers). The synthetic steps
validate the implementation first, exactly as the book prescribes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from wifi_sensing.array import (cluster_peaks, direct_path_likelihood, find_doa_peaks, find_peaks_2d,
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


def step_real_heatmap(inst: int = 0):
    """Checkpoint H: a 2D angle-delay heatmap from real Intel 5300 CSI (SignFi)."""
    if not signfi_path("lab_276_dl").exists():
        return None, dict(status="PENDING: SignFi (Intel 5300 CSI) not downloaded (docs/datasets.md)")
    d = load_signfi()
    df = 625e3                                 # 20 MHz grouping (every 2nd tone), approximately uniform
    H = d.csi[inst, 0].astype(complex).T       # first packet: (M=3, N=30)
    Hs = sanitize_linear_multi(H.T).T
    taus = np.arange(-200, 401) * 1e-9
    P, L = spotfi_music(Hs, taus, THETAS, n_paths=None, df=df)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.pcolormesh(taus * 1e9, np.rad2deg(THETAS), P, shading="auto", vmin=-30, vmax=0)
    ax.set(xlabel="relative ToF (ns)", ylabel="AoA (deg, uncalibrated)", title="Checkpoint H: SpotFi on real Intel 5300 CSI (SignFi)")
    fig.colorbar(im, ax=ax, label="dB")
    return fig, dict(paths_mdl=int(L), peaks=find_peaks_2d(P, THETAS, taus, 3)[:, :2].round(1).tolist())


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
    md = f"""
## Block H -- SpotFi

| Check | Result |
|---|---|
| Single path at (25 deg, 70 ns): 2D peak | ({a['peak_theta_deg']:.0f} deg, {a['peak_tau_ns']:.0f} ns); smoothed column == kron(a_ant, a_sub): {a['kron_matches_block']} |
| Smoothed CSI matrix shape | {h['smoothed_shape']} (not 30 x 30) |
| Three paths, truth (deg, ns) {h['truth']} | 2D peaks {h['peaks']} |
| Ambiguity resolution | {amb} |
| Direct path via clustering + likelihood (strongest path is a reflection at {dp['strongest_cluster_theta_deg']:.1f} deg) | chosen {dp['direct_theta_deg']:.1f} deg (truth {dp['true_direct_deg']:.0f} deg); earliest cluster: {dp['earliest_cluster']} |
| Checkpoint H (real Intel 5300 CSI) | {m['real'].get('status', f"heatmap computed, MDL paths {m['real'].get('paths_mdl')}")} |
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
