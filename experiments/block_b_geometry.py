"""Block B -- geometry, Fresnel zones and blind spots (Chapter 7, Steps 1.7-1.12).

Checkpoint B: a sensitivity heatmap with Fresnel ellipses visible without having
drawn them, plus a waterfall plot showing fringes. Keep both figures -- the
measured version is overlaid on them in Step 3.17.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from wifi_sensing.constants import C, wavelength
from wifi_sensing.sim.geometry import (breathing, count_fringes, csi_from_geometry, default_static_taps,
                                       dominant_zone_period, expected_fringes, fresnel_ellipse, fresnel_normal,
                                       path_length, perpendicular_walk, sensitivity_map, subcarrier_freqs)
from wifi_sensing.sim.impairments import add_csi_noise

from .common import banner, save, write_metrics

BLOCK = "block_b_geometry"
FC = 5.8e9
LAM = wavelength(FC)
P_TX, P_RX = np.array([0.0, 0.0]), np.array([4.0, 0.0])
SUBS = subcarrier_freqs(FC, 57)
STATIC = default_static_taps(P_TX, P_RX)


def step_1_7_1_8_path_length():
    """Bistatic path length and the phase it produces.

    "Forgetting the bistatic factor" (Section 7.8): the familiar ~2 dx only holds
    when the target is far from the link compared with the TX-RX spacing. Near
    the link it is much smaller -- compute Equation (7.1), never assume.
    """
    factors = {}
    for y in [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]:
        p = np.array([2.0, y])
        n = fresnel_normal(p, P_TX, P_RX)
        factors[y] = float((path_length(p + 1e-4 * n, P_TX, P_RX)[0] - path_length(p, P_TX, P_RX)[0]) / 1e-4)
    p = np.array([2.0, 1.0])
    d0 = path_length(p, P_TX, P_RX)[0]
    dphi = 2 * np.pi * (2 * 5e-3) / LAM
    return dict(path_length_m=float(d0), tau_ns=float(d0 / C * 1e9), bistatic_factor_on_bisector=factors,
                eq_7_5_phase_rad=float(dphi), wavelength_cm=LAM * 100)


def step_1_9_1_10_walk(T: int = 2000, duration: float = 10.0):
    """Walk perpendicular to the link; waterfall of |H[k, t]|; count fringes and verify."""
    t = np.linspace(0, duration, T)
    traj = perpendicular_walk(t, x=2.0, y0=0.3, y1=2.3)
    H = csi_from_geometry(traj, P_TX, P_RX, FC, SUBS, STATIC, refl_gain=0.5)
    d = path_length(traj, P_TX, P_RX)
    k0 = SUBS.size // 2
    measured = count_fringes(np.abs(H[:, k0]))
    lam_k = C / SUBS[k0]
    expected = expected_fringes(d, lam_k)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    im = axs[0].imshow(np.abs(H).T, aspect="auto", origin="lower", extent=[t[0], t[-1], -28, 28], cmap="viridis")
    axs[0].set(xlabel="time (s)", ylabel="subcarrier index", title="Step 1.9: CSI waterfall |H[k,t]| -- Fresnel fringes")
    fig.colorbar(im, ax=axs[0], label="|H|")
    axs[1].plot(t, np.abs(H[:, k0]), lw=0.8)
    axs[1].set(xlabel="time (s)", ylabel="|H| centre subcarrier",
               title=f"Step 1.10: {measured} fringes counted, {expected:.1f} expected")
    return fig, dict(fringes_counted=measured, fringes_expected=expected, path_change_m=float(d[-1] - d[0]))


def step_1_11_sensitivity_map():
    """Perturb a target by 1 cm at every grid point; Fresnel ellipses emerge undrawn.

    Left/middle: a zoom at 2 mm resolution, where the zones (~3 cm) are resolved.
    Right: the whole room at 5 mm, block-averaged to 5 cm -- the sensitivity
    ENVELOPE, dense near the line of sight and fading away from it.
    """
    eps = 0.002                      # 2 mm perturbation (< lambda/8) keeps the map a local derivative
    zoom = (1.3, 2.7, 0.15, 0.85)
    xs, ys, S = sensitivity_map(P_TX, P_RX, FC, SUBS, STATIC, zoom, n=(700, 350), eps=eps, refl_gain=0.5)
    room = (-0.5, 4.5, -2.0, 2.0)
    xr, yr, Sr = sensitivity_map(P_TX, P_RX, FC, SUBS, STATIC, room, n=(1000, 800), eps=eps, refl_gain=0.5)
    b = 10
    Sr_env = Sr.reshape(80, b, 100, b).mean(axis=(1, 3))

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.0), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    logS = np.log10(S + 1e-12)
    for ax, overlay in zip(axs[:2], [False, True]):
        ax.imshow(logS, origin="lower", extent=zoom, cmap="magma", vmin=np.percentile(logS, 2),
                  vmax=np.percentile(logS, 99.5), aspect="auto")
        if overlay:
            for z in range(1, 80):
                e = fresnel_ellipse(P_TX, P_RX, z, C / FC, num=2000)
                ax.plot(e[:, 0], e[:, 1], "c-", lw=0.5, alpha=0.8)
            ax.set_xlim(zoom[:2]); ax.set_ylim(zoom[2:])
        ax.set(xlabel="x (m)", ylabel="y (m)",
               title="Step 1.11 (zoom, 2 mm grid): nothing drawn" if not overlay
               else "same + analytic Fresnel boundaries (cyan)")
    im = axs[2].imshow(np.log10(Sr_env + 1e-12), origin="lower", extent=room, cmap="magma", aspect="equal")
    axs[2].plot(*P_TX, "c^", ms=8); axs[2].plot(*P_RX, "cv", ms=8)
    axs[2].add_patch(plt.Rectangle(zoom[::2], zoom[1] - zoom[0], zoom[3] - zoom[2], fill=False, ec="c", lw=1))
    axs[2].set(xlabel="x (m)", ylabel="y (m)", title="whole room: sensitivity envelope (5 cm blocks)")
    fig.colorbar(im, ax=axs[2], shrink=0.8, label="log10 mean ||H(p+2mm)|-|H(p)||")

    # Quantitative check: along the bisector the blind spots repeat once per Fresnel zone.
    yb = np.linspace(0.3, 1.0, 1400)
    _, _, Sb = sensitivity_map(P_TX, P_RX, FC, SUBS, STATIC, (2.0, 2.0, 0.3, 1.0), n=(1, 1400), eps=eps, refl_gain=0.5)
    period = dominant_zone_period(yb, Sb[:, 0], 2.0, P_TX, P_RX, C / FC)
    return fig, dict(zoom_grid_mm=2.0, sensitivity_period_zones=period)


def _breathing_power(center, T=1200, fs=20.0, snr_db=45.0, seed=0):
    t = np.arange(T) / fs
    chest = breathing(t, center, fresnel_normal(center, P_TX, P_RX), displacement=5e-3, rate_hz=0.25)
    H = csi_from_geometry(chest, P_TX, P_RX, FC, SUBS, STATIC, refl_gain=0.5)
    H = add_csi_noise(H, snr_db, np.random.default_rng(seed))
    a = np.abs(H[:, SUBS.size // 2])
    a = a - a.mean()
    spec = np.abs(np.fft.rfft(a * np.hanning(T))) ** 2
    f = np.fft.rfftfreq(T, 1 / fs)
    band = (f > 0.1) & (f < 0.7)
    f_peak = float(f[band][np.argmax(spec[band])])
    p_fund = float(spec[np.argmin(np.abs(f - 0.25))])
    return t, a, f, spec, f_peak, p_fund


def step_1_12_breathing_and_blind_spot():
    """Breathing (5 mm at 0.25 Hz): recover the rate, then move to a blind spot and lose it."""
    ys = np.linspace(0.8, 1.2, 81)                         # 5 mm steps across a few zones
    powers = [_breathing_power(np.array([2.0, y]))[5] for y in ys]
    good_y, blind_y = ys[int(np.argmax(powers))], ys[int(np.argmin(powers))]
    good = _breathing_power(np.array([2.0, good_y]))
    blind = _breathing_power(np.array([2.0, blind_y]))

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
    axs[0].plot(ys * 100, 10 * np.log10(np.array(powers) / max(powers)), "o-", ms=3)
    axs[0].set(xlabel="chest y position (cm)", ylabel="power at 0.25 Hz (dB rel. max)",
               title="Step 1.12: sensitivity vs position")
    for ax, (lab, y, r) in zip(axs[1:], [("good spot", good_y, good), ("blind spot", blind_y, blind)]):
        _, _, f, spec, f_peak, _ = r
        ax.plot(f, 10 * np.log10(spec / good[3].max() + 1e-12))
        ax.axvline(0.25, color="k", ls="--", lw=0.8)
        ax.set(xlim=(0, 1.0), ylim=(-60, 3), xlabel="Hz", ylabel="dB (rel. good-spot peak)",
               title=f"{lab} (y = {100 * y:.1f} cm): peak at {f_peak:.2f} Hz")
    drop = 10 * np.log10(blind[5] / good[5])
    return fig, dict(good_y_m=float(good_y), blind_y_m=float(blind_y), rate_good_hz=good[4], rate_blind_hz=blind[4],
                     fundamental_drop_db=float(drop), zone_spacing_mm_on_bisector=float(1000 * (ys[1] - ys[0])))


def step_1_12_static_ratio_sweep():
    """Optional experiment 5: how weak can the dynamic path get before breathing is lost?"""
    rows = []
    for g in [0.5, 0.15, 0.05, 0.015, 0.005]:
        t = np.arange(1200) / 20.0
        c = np.array([2.0, 1.0])
        chest = breathing(t, c, fresnel_normal(c, P_TX, P_RX))
        H = csi_from_geometry(chest, P_TX, P_RX, FC, SUBS, STATIC, refl_gain=g)
        ratio_db = 20 * np.log10(g / path_length(c, P_TX, P_RX)[0] ** 2 / 1.0)
        H = add_csi_noise(H, 45.0, np.random.default_rng(1))
        a = np.abs(H[:, 28]); a = a - a.mean()
        spec = np.abs(np.fft.rfft(a * np.hanning(a.size))) ** 2
        f = np.fft.rfftfreq(a.size, 1 / 20.0)
        band = (f > 0.1) & (f < 0.7)
        rows.append(dict(dyn_to_static_db=float(ratio_db), rate_hz=float(f[band][np.argmax(spec[band])])))
    return rows


def run_all():
    banner("Block B -- geometry and Fresnel zones (Steps 1.7-1.12)")
    m = {"1.7-1.8": step_1_7_1_8_path_length()}
    print("Step 1.7-1.8:", m["1.7-1.8"])
    for name, fn in [("1.9-1.10", step_1_9_1_10_walk), ("1.11", step_1_11_sensitivity_map),
                     ("1.12", step_1_12_breathing_and_blind_spot)]:
        fig, r = fn()
        save(fig, BLOCK, f"step_{name.replace('.', '_')}")
        m[name] = r
        print(f"Step {name}: {r}")
    m["1.12_sweep"] = step_1_12_static_ratio_sweep()
    print("Step 1.12 sweep:", m["1.12_sweep"])
    w, b = m["1.9-1.10"], m["1.12"]
    md = f"""
## Block B -- geometry (simulation)

| Check | Result |
|---|---|
| Bistatic factor dd/dx on the bisector at y = {', '.join(f'{y:g}' for y in m['1.7-1.8']['bistatic_factor_on_bisector'])} m | {', '.join(f'{v:.2f}' for v in m['1.7-1.8']['bistatic_factor_on_bisector'].values())} (approaches 2 only far from the link) |
| Eq. 7.5 phase swing for 5 mm chest motion at 5.8 GHz | {m['1.7-1.8']['eq_7_5_phase_rad']:.2f} rad |
| Perpendicular walk: fringes counted vs lambda/2 path changes | {w['fringes_counted']} vs {w['fringes_expected']:.1f} |
| Sensitivity map: period of blind spots along the bisector | {m['1.11']['sensitivity_period_zones']:.3f} Fresnel zones (theory 1.000) |
| Breathing rate recovered at the good spot | {b['rate_good_hz']:.3f} Hz (true 0.250) |
| Breathing at the blind spot | 0.25 Hz component {b['fundamental_drop_db']:.1f} dB lower; peak moves to {b['rate_blind_hz']:.2f} Hz |
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
