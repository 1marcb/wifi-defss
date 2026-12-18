"""Block C -- hardware impairments and phase sanitization (Chapter 8, Steps 1.13-1.18).

Checkpoint C: a sanitize/ module with three validated methods and a quantitative
RMS-phase-error-versus-SNR table. "This table is a portfolio artefact; almost
nobody produces one."
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from wifi_sensing.constants import C, wavelength
from wifi_sensing.sanitize import (arc_angle, fit_circle, mobius_amplification, phase_rmse, sanitize_conj,
                                   sanitize_linear, sanitize_linear_listing_8_1, sanitize_linear_lstsq,
                                   sanitize_ratio)
from wifi_sensing.sim.array_sim import two_antenna_breathing_scene
from wifi_sensing.sim.geometry import path_length
from wifi_sensing.sim.impairments import add_csi_noise, add_impairments

from .common import banner, save, write_metrics

BLOCK = "block_c_sanitize"
FC = 5.8e9
LAM = wavelength(FC)
K = 30
SUB_IDX = 2 * (np.arange(K) - K // 2)        # 30 reported tones, every 2nd FFT bin (Intel-5300-like)


def scene(T: int = 600):
    return two_antenna_breathing_scene(FC, LAM, T=T, K=K)


def step_1_13_1_14_scribble(seed: int = 0):
    """Add STO/PLL/CFO impairments; raw phase across subcarriers for 20 packets is a scribble."""
    s = scene()
    H = s["H"][:20, :, 0]
    Hd = add_impairments(s["H"][:20], np.random.default_rng(seed), subcarrier_idx=SUB_IDX)[:, :, 0]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    axs[0].plot(SUB_IDX, np.unwrap(np.angle(H), axis=1).T, lw=0.8)
    axs[0].set(xlabel="subcarrier index", ylabel="unwrapped phase (rad)", title="clean CSI: 20 packets overlap")
    axs[1].plot(SUB_IDX, np.unwrap(np.angle(Hd), axis=1).T, lw=0.8)
    axs[1].set(xlabel="subcarrier index", title="Step 1.14: with impairments -- the scribble")
    slopes = np.polyfit(SUB_IDX, np.unwrap(np.angle(Hd), axis=1).T, 1)[0]
    return fig, dict(slope_std_rad_per_bin=float(np.std(slopes)))


def step_1_15_shared_clock(seed: int = 1):
    """Two antennas on one card: the impairment phasor must be identical on both."""
    s = scene()
    Hd = add_impairments(s["H"], np.random.default_rng(seed), subcarrier_idx=SUB_IDX)
    e0 = Hd[:, :, 0] / s["H"][:, :, 0]
    e1 = Hd[:, :, 1] / s["H"][:, :, 1]
    return dict(max_impairment_difference=float(np.max(np.abs(e0 - e1))))


def step_1_16_methods(seed: int = 2):
    """All three methods on 20 dirty packets, against the same method on clean CSI."""
    s = scene()
    Hc = s["H"][:20]
    Hd = add_impairments(Hc, np.random.default_rng(seed), subcarrier_idx=SUB_IDX)
    out = {"linear": (sanitize_linear(Hd[:, :, 0]), sanitize_linear(Hc[:, :, 0])),
           "conjugate": (sanitize_conj(Hd)[:, :, 0], sanitize_conj(Hc)[:, :, 0]),
           "ratio": (sanitize_ratio(Hd), sanitize_ratio(Hc))}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, (name, (dirty, clean)) in zip(axs, out.items()):
        ax.plot(SUB_IDX, np.angle(dirty).T, lw=0.8)
        ax.plot(SUB_IDX, np.angle(clean[0]), "k--", lw=1.5, label="method on clean CSI")
        ax.set(title=f"{name}: 20 dirty packets", xlabel="subcarrier index", ylabel="phase (rad)")
        ax.legend(loc="lower left", fontsize=7)
    fig.suptitle("Step 1.16: after sanitization the scribble collapses")
    return fig, {k: phase_rmse(d, c) for k, (d, c) in out.items()}


def step_1_17_benchmark(snrs=(0, 5, 10, 15, 20, 25, 30), n_seeds: int = 5):
    """RMS phase error vs SNR for every method, against simulated ground truth (Listing 8.2)."""
    s = scene(T=300)
    Hc = s["H"]
    rows = {snr: {} for snr in snrs}
    for snr in snrs:
        acc = {}
        for seed in range(n_seeds):
            rng = np.random.default_rng(100 * snr + seed)
            Hn = add_csi_noise(Hc, snr, rng)
            Hd = add_impairments(Hn, rng, subcarrier_idx=SUB_IDX)
            r = {
                "raw": phase_rmse(Hd[:, :, 0], Hc[:, :, 0]),
                "linear (Listing 8.1 as printed)": phase_rmse(sanitize_linear_listing_8_1(Hd[:, :, 0]),
                                                              sanitize_linear_listing_8_1(Hc[:, :, 0])),
                "linear (8.4-8.6, centred k)": phase_rmse(sanitize_linear(Hd[:, :, 0]), sanitize_linear(Hc[:, :, 0])),
                "linear (least squares)": phase_rmse(sanitize_linear_lstsq(Hd[:, :, 0]), sanitize_linear_lstsq(Hc[:, :, 0])),
                "conjugate": phase_rmse(sanitize_conj(Hd)[:, :, 0], sanitize_conj(Hc)[:, :, 0]),
                "ratio": phase_rmse(sanitize_ratio(Hd), sanitize_ratio(Hc)),
                "linear vs RAW clean (ToF lost)": phase_rmse(sanitize_linear_lstsq(Hd[:, :, 0]), Hc[:, :, 0]),
            }
            for k, v in r.items():
                acc.setdefault(k, []).append(v)
        rows[snr] = {k: float(np.mean(v)) for k, v in acc.items()}

    methods = list(rows[snrs[0]].keys())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for mth in methods:
        ax.plot(snrs, [rows[s_][mth] for s_ in snrs], marker="o", ms=4, label=mth, ls="--" if "RAW" in mth else "-")
    ax.axhline(np.pi / np.sqrt(3), color="k", lw=0.8, ls=":", label="pi/sqrt(3): no information")
    ax.set(xlabel="CSI SNR (dB)", ylabel="RMS phase error (rad)", title="Step 1.17: sanitization benchmark vs ground truth")
    ax.legend(fontsize=7)
    return fig, rows


def step_1_17_sto_sweep(snr_db: float = 10.0, stds=(1, 3, 6, 10), n_seeds: int = 5):
    """Why linear detrending 'degrades first': larger timing offsets mean steeper phase ramps,
    so noise pushes adjacent-subcarrier steps past pi and unwrapping fails. Conjugate
    multiplication and the ratio cancel the ramp instead of estimating it."""
    Hc = scene(T=300)["H"]
    rows = {}
    for sd in stds:
        acc = {"linear (least squares)": [], "conjugate / ratio": []}
        for seed in range(n_seeds):
            rng = np.random.default_rng(7 + 31 * sd + seed)
            Hd = add_impairments(add_csi_noise(Hc, snr_db, rng), rng, delta_std=sd, subcarrier_idx=SUB_IDX)
            acc["linear (least squares)"].append(phase_rmse(sanitize_linear_lstsq(Hd[:, :, 0]), sanitize_linear_lstsq(Hc[:, :, 0])))
            acc["conjugate / ratio"].append(phase_rmse(sanitize_ratio(Hd), sanitize_ratio(Hc)))
        rows[sd] = {k: float(np.mean(v)) for k, v in acc.items()}
    return rows


def mobius_sweep(z_arc_rad: float = np.deg2rad(36.0), rhos=(1.1, 1.25, 1.5, 2, 3, 5, 10, 30)):
    """Analytic Moebius check: q = (a z + S1) / (a z + S2) with |S2| = rho |a|.

    The pole sits at z = -S2/a, a distance rho from the origin. As rho -> 1 the
    pole approaches the unit circle and a short arc of z maps to a long arc of q.
    For each rho, report the best and median arc gain over where the arc sits
    relative to the pole (the static phase chi).
    """
    z = np.exp(1j * np.linspace(0, z_arc_rad, 400))
    out = []
    for rho in rhos:
        gains = []
        for chi in np.linspace(0, 2 * np.pi, 72, endpoint=False):
            q = (z + 5.0) / (z + rho * np.exp(1j * chi))
            c, _ = fit_circle(q)
            gains.append(arc_angle(q, c) / z_arc_rad)
        out.append(dict(rho=float(rho), best=float(np.max(gains)), median=float(np.median(gains))))
    return out


def step_1_18_mobius():
    """Plot the complex trajectory of the CSI ratio during breathing; measure arc amplification.

    Strong wall reflections create deep frequency-selective fades; on subcarriers
    where antenna 2's static component is weak, the ratio's arc is amplified.
    """
    s = two_antenna_breathing_scene(FC, LAM, T=600, K=K, wall_gains=(0.9, 0.8))
    H = s["H"]
    d = path_length(s["chest"], s["p_tx"], s["rx"][0])
    lam_k = C / s["subcarriers"]
    res = [mobius_amplification(H[:, k, 0], H[:, k, 1], d, lam_k[k]) for k in range(K)]
    gains = np.array([r["arc_gain"] for r in res])
    swing = np.array([r["phase_swing_gain"] for r in res])
    kbest = int(np.argmax(gains))
    r = res[kbest]

    sweep = mobius_sweep(r["z_arc"])
    static_ratio = np.abs(H[:, :, 1].mean(0))         # |S2| per subcarrier (time-average ~ static part)

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    h1 = H[:, kbest, 0]
    axs[0].plot(h1.real, h1.imag, "C0-")
    axs[0].set(title=f"antenna 1, subcarrier {kbest}: H1(t)", xlabel="Re", ylabel="Im")
    axs[0].locator_params(nbins=4)
    q = r["q"]
    th = np.linspace(0, 2 * np.pi, 400)
    circ = r["center"] + r["radius"] * np.exp(1j * th)
    axs[1].plot(circ.real, circ.imag, "k:", lw=0.8, label="fitted circle")
    axs[1].plot(q.real, q.imag, "C3-", lw=2, label="q = H1/H2")
    axs[1].plot(r["center"].real, r["center"].imag, "k+")
    axs[1].set(title=f"Step 1.18: ratio arc {np.rad2deg(r['q_arc']):.0f} deg vs z arc {np.rad2deg(r['z_arc']):.0f} deg",
               xlabel="Re", ylabel="Im", aspect="equal")
    axs[1].legend(fontsize=7)
    ax2 = axs[2]
    ax2.bar(np.arange(K), gains, color="C3", alpha=0.7, label="arc gain")
    ax2.axhline(1, color="k", lw=0.8)
    ax2.set(xlabel="subcarrier", ylabel="arc gain (q arc / z arc)", title="arc gain vs |S2| per subcarrier")
    ax2b = ax2.twinx()
    ax2b.plot(np.arange(K), static_ratio, "k.-", lw=0.8, label="|S2| (antenna 2 static)")
    ax2b.set_ylabel("|S2|")
    axs[3].semilogx([w["rho"] for w in sweep], [w["best"] for w in sweep], "o-", label="best static phase")
    axs[3].semilogx([w["rho"] for w in sweep], [w["median"] for w in sweep], "s--", label="median static phase")
    axs[3].axhline(1, color="k", lw=0.8)
    axs[3].set(xlabel="|S2| / |a2| (denominator static-to-dynamic)", ylabel="arc gain",
               title="analytic Moebius sweep: gain needs a weak denominator")
    axs[3].legend(fontsize=7)
    corr = float(np.corrcoef(np.log(gains), np.log(static_ratio))[0, 1])
    return fig, dict(best_subcarrier=kbest, arc_gain_best=float(gains.max()), arc_gain_median=float(np.median(gains)),
                     arc_gain_min=float(gains.min()), z_arc_deg=float(np.rad2deg(r["z_arc"])),
                     corr_log_gain_vs_log_S2=corr, phase_swing_gain_median=float(np.median(swing)),
                     circle_fit_rms=float(np.sqrt(np.mean((np.abs(q - r["center"]) - r["radius"]) ** 2)) / r["radius"]),
                     analytic_sweep=sweep)


def run_all():
    banner("Block C -- impairments and phase sanitization (Steps 1.13-1.18)")
    m = {}
    fig, m["1.13-1.14"] = step_1_13_1_14_scribble(); save(fig, BLOCK, "step_1_14_scribble")
    m["1.15"] = step_1_15_shared_clock()
    fig, m["1.16"] = step_1_16_methods(); save(fig, BLOCK, "step_1_16_methods")
    fig, rows = step_1_17_benchmark(); save(fig, BLOCK, "step_1_17_benchmark")
    m["1.17"] = {str(k): v for k, v in rows.items()}
    sto = step_1_17_sto_sweep()
    m["1.17_sto"] = {str(k): v for k, v in sto.items()}
    fig, m["1.18"] = step_1_18_mobius(); save(fig, BLOCK, "step_1_18_mobius")
    for k, v in m.items():
        print(f"Step {k}: {v}")

    methods = list(next(iter(rows.values())).keys())
    head = "| SNR (dB) | " + " | ".join(methods) + " |"
    sep = "|---" * (len(methods) + 1) + "|"
    body = "\n".join(f"| {snr} | " + " | ".join(f"{rows[snr][mm]:.3f}" for mm in methods) + " |" for snr in rows)
    mob = m["1.18"]
    sto_rows = "\n".join(f"| {sd} | {v['linear (least squares)']:.3f} | {v['conjugate / ratio']:.3f} |" for sd, v in sto.items())
    sweep_rows = "\n".join(f"| {w['rho']:g} | {w['best']:.2f} | {w['median']:.2f} |" for w in mob["analytic_sweep"])
    md = f"""
## Block C -- phase sanitization (simulation)

RMS phase error (rad) against simulated ground truth, mean of 5 seeds, 300 packets,
30 subcarriers, STO std 3 samples + uniform PLL phase + CFO drift. Each method is
scored against the SAME method applied to the clean CSI; the last column scores
linear detrending against the raw clean phase to show the time of flight it destroys.
Random phase scores pi/sqrt(3) = 1.814.

{head}
{sep}
{body}

Notes.
- Conjugate multiplication and the ratio have IDENTICAL phase by construction:
  angle(H1 H2*) = angle(H1 / H2). They differ only in amplitude (where the Moebius effect lives).
- Listing 8.1 as printed uses uncentred indices f = arange(K); its offset term then leaves a
  random per-packet constant (slope x mean(f)), so it barely beats raw phase. Centring k fixes it.
- At moderate SNR linear least squares scores lower than conj/ratio, but against a DIFFERENT
  target: it has also removed the true time of flight (last column: ~0.50 rad floor, never better).
  Conj/ratio combine the noise of two antennas, hence their ~sqrt(2)-larger residual.

Why linear "degrades first" (SNR 10 dB, varying the timing-offset spread):

| STO std (samples) | linear (least squares) | conjugate / ratio |
|---|---|---|
{sto_rows}

Shared clock (Step 1.15): max |impairment(ant 1) - impairment(ant 2)| = {m['1.15']['max_impairment_difference']:.1e}

Moebius claim (Step 1.18), breathing 5 mm at 0.25 Hz, strong wall reflections (deep fades):
the dynamic phasor sweeps {mob['z_arc_deg']:.0f} deg; the CSI ratio sweeps a circular arc (fit residual
{100 * mob['circle_fit_rms']:.4f} % of the radius) that is {mob['arc_gain_median']:.2f}x the source arc on the median
subcarrier and {mob['arc_gain_best']:.2f}x on the best (min {mob['arc_gain_min']:.2f}x). Across subcarriers,
log(arc gain) vs log(|S2|) correlation = {mob['corr_log_gain_vs_log_S2']:.2f}: amplification happens where the
denominator antenna's static component is weak. Analytic sweep (|S2|/|a2| -> arc gain, best / median static phase):

| abs(S2)/abs(a2) | best | median |
|---|---|---|
{sweep_rows}

Reading: the Moebius map CAN amplify a breathing arc (up to ~8x when the denominator's static
component is barely larger than its dynamic one), but for most static phases it compresses it
(median < 1), and in a static-dominated room (|S2|/|a2| ~ 10 here) the gain is ~1.1x. The
ratio's raw phase swing is still {mob['phase_swing_gain_median']:.2f}x a single antenna's (median subcarrier):
"amplification" is conditional on geometry, not a free lunch.
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
