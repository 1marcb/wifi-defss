"""Block A -- OFDM and the origin of CSI (Chapter 6, Steps 1.1-1.6).

Checkpoint A: a clean constellation; |H[k]| and angle H[k] across subcarriers
with visible frequency-selective fading; recovered vs true channel overlaid;
the cyclic-prefix demonstration.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import argrelmin

from wifi_sensing.constants import active_mask
from wifi_sensing.sim import constellation, evm_db, ofdm_link, ofdm_tx, qam16, qam16_demap, qam16_map

from .common import banner, save, write_metrics

BLOCK = "block_a_ofdm"
N, N_CP = 64, 16
TAPS = {0: 1.0 + 0j, 3: 0.5 * np.exp(1j * 1.1), 7: 0.25 * np.exp(-1j * 0.4)}   # Listing 6.1


def step_1_1_constellation(seed: int = 0):
    """16-QAM mapper: Gray-coded, unit average power, round-trips through the demapper."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, 4 * 4000)
    sym = qam16_map(bits)
    roundtrip = bool(np.array_equal(qam16_demap(sym), bits))
    pts = constellation()

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(sym.real, sym.imag, s=4, alpha=0.3, label="mapped symbols")
    for p in pts:
        b = qam16_demap(np.array([p]))
        ax.annotate("".join(map(str, b)), (p.real, p.imag), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7)
    ax.set(xlabel="I", ylabel="Q", title="Step 1.1: Gray-coded 16-QAM", aspect="equal")
    m = dict(avg_power=float(np.mean(np.abs(sym) ** 2)), roundtrip_ok=roundtrip)
    return fig, m


def step_1_2_transmitter(seed: int = 1):
    """IFFT + cyclic prefix. The prefix is a copy of the symbol's last N_cp samples."""
    rng = np.random.default_rng(seed)
    x = ofdm_tx(qam16(N, rng), N_CP)
    cp_ok = bool(np.allclose(x[:N_CP], x[-N_CP:]))
    fig, ax = plt.subplots(figsize=(7, 2.6))
    n = np.arange(x.size)
    ax.plot(n, np.abs(x), lw=1)
    ax.axvspan(0, N_CP, color="C1", alpha=0.2, label="cyclic prefix")
    ax.axvspan(x.size - N_CP, x.size, color="C2", alpha=0.2, label="copied from here")
    ax.set(xlabel="sample n", ylabel="|x[n]|", title="Step 1.2: one OFDM symbol (N=64, N_cp=16)")
    ax.legend(loc="upper right")
    return fig, dict(cp_equals_tail=cp_ok, samples=int(x.size))


def step_1_3_channel():
    """Tapped delay line h[n] and its frequency response H[k] = FFT(h)."""
    h = np.zeros(max(TAPS) + 1, complex)
    for d, a in TAPS.items():
        h[d] = a
    H = np.fft.fftshift(np.fft.fft(h, N))
    k = np.arange(-N // 2, N // 2)
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
    axs[0].stem(np.arange(h.size), np.abs(h))
    axs[0].set(xlabel="delay (samples, 50 ns each at 20 MHz)", ylabel="|h[n]|", title="Step 1.3: impulse response")
    axs[1].plot(k, 20 * np.log10(np.abs(H)))
    axs[1].set(xlabel="subcarrier k", ylabel="|H[k]| (dB)", title="frequency-selective response")
    return fig, dict(max_delay_samples=max(TAPS))


def step_1_4_1_5_csi_and_validation(seed: int = 42, snr_db: float = 30.0):
    """Receiver -> first CSI; validate H_hat against FFT(h) at the noise floor (Checkpoint A)."""
    rng = np.random.default_rng(seed)
    act = active_mask("ht20")
    r = ofdm_link(TAPS, snr_db, rng, N, N_CP, active=act)
    a = r.active
    mse = float(np.mean(np.abs(r.H_hat[a] - r.H_true[a]) ** 2))
    rel_err = np.abs(r.H_hat[a] - r.H_true[a]) / np.abs(r.H_true[a])

    k = np.fft.fftfreq(N, 1 / N).astype(int)
    order = np.argsort(k)
    fig, axs = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    axs[0].plot(k[order], 20 * np.log10(np.abs(r.H_true[order])), "k-", lw=1.5, label="true FFT(h)")
    axs[0].plot(k[order], 20 * np.log10(np.abs(r.H_hat[order])), "o", ms=3, label="recovered H_hat (NaN on nulls)")
    axs[0].set(ylabel="|H[k]| (dB)", title=f"Steps 1.4-1.5: recovered vs true channel, SNR {snr_db:.0f} dB (HT20 tones)")
    axs[0].legend()
    axs[1].plot(k[order], np.unwrap(np.angle(r.H_true[order])), "k-", lw=1.5)
    axs[1].plot(k[order], np.angle(r.H_hat[order]), "o", ms=3)
    axs[1].set(xlabel="subcarrier k", ylabel="angle H[k] (rad)")
    m = dict(snr_db=snr_db, mse=mse, predicted_noise_floor=r.noise_var_bin, mse_over_floor=mse / r.noise_var_bin,
             median_rel_err=float(np.median(rel_err)), nulls_are_nan=bool(np.isnan(r.H_hat[~a]).all()),
             data_evm_db=evm_db(r.data_eq[:, a], r.data_tx[:, a]))
    return fig, m


def step_1_6_break_it(seed: int = 3, snr_db: float = 35.0):
    """Remove the prefix, then exceed it: watch inter-symbol interference return."""
    act = active_mask("ht20")
    cases = [
        ("N_cp = 16, delay spread 7", TAPS, N_CP),
        ("N_cp = 0 (no prefix)", TAPS, 0),
        ("N_cp = 16, tap at delay 20", {**TAPS, 20: 0.4 * np.exp(1j * 2.0)}, N_CP),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.5))
    evms = {}
    for ax, (label, taps, ncp) in zip(axs, cases):
        r = ofdm_link(taps, snr_db, np.random.default_rng(seed), N, ncp, n_data=30, active=act)
        d = r.data_eq[:, act].ravel()
        e = evm_db(r.data_eq[:, act], r.data_tx[:, act])
        evms[label] = e
        ax.scatter(d.real, d.imag, s=2, alpha=0.4)
        ax.set(title=f"{label}\nEVM {e:.1f} dB", xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), aspect="equal")
    fig.suptitle("Step 1.6: the cyclic prefix turns linear convolution into circular convolution")
    return fig, dict(evm_db=evms)


def step_1_6_snr_sweep(seed: int = 4):
    """Experiment 3: median channel-estimation error from 0 to 40 dB."""
    act = active_mask("ht20")
    snrs = np.arange(0, 41, 5)
    med = []
    for s in snrs:
        errs = []
        for trial in range(20):
            r = ofdm_link(TAPS, s, np.random.default_rng(seed * 1000 + trial + 50 * int(s)), N, N_CP, n_data=1, active=act)
            errs.append(np.abs(r.H_hat[act] - r.H_true[act]) / np.abs(r.H_true[act]))
        med.append(float(np.median(np.concatenate(errs))))
    slope = float(np.polyfit(snrs, 20 * np.log10(med), 1)[0])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.semilogy(snrs, med, "o-")
    ax.set(xlabel="SNR (dB)", ylabel="median |H_hat - H| / |H|", title="Step 1.6 exp. 3: estimation error vs SNR")
    return fig, dict(snr_db=snrs.tolist(), median_rel_err=med, slope_db_per_db=slope)


def step_1_6_nulls_vs_delay():
    """Experiment 5: deep nulls across subcarriers vs delay spread (2-tap channel: exactly D nulls)."""
    rows = []
    for D in range(1, 11):
        h = np.zeros(D + 1, complex)
        h[0], h[D] = 1.0, 0.8
        Hm = np.abs(np.fft.fft(h, N))
        n_min = int(argrelmin(np.concatenate([Hm, Hm[:1]]), mode="wrap")[0].size)
        rows.append((D, n_min))
    full = np.abs(np.fft.fft(np.array([TAPS.get(i, 0) for i in range(max(TAPS) + 1)]), N))
    return dict(two_tap_nulls=rows, book_channel_nulls=int(argrelmin(full, mode="wrap")[0].size))


def run_all():
    banner("Block A -- OFDM and the origin of CSI (Steps 1.1-1.6)")
    metrics = {}
    for name, fn in [("1.1", step_1_1_constellation), ("1.2", step_1_2_transmitter), ("1.3", step_1_3_channel),
                     ("1.4-1.5", step_1_4_1_5_csi_and_validation), ("1.6", step_1_6_break_it),
                     ("1.6_snr", step_1_6_snr_sweep)]:
        fig, m = fn()
        save(fig, BLOCK, f"step_{name.replace('.', '_')}")
        metrics[name] = m
        print(f"Step {name}: {m}")
    metrics["1.6_nulls"] = step_1_6_nulls_vs_delay()
    print("Step 1.6 nulls:", metrics["1.6_nulls"])

    v = metrics["1.4-1.5"]
    md = f"""
## Block A -- OFDM (simulation)

| Check | Result |
|---|---|
| 16-QAM average power | {metrics['1.1']['avg_power']:.3f} (target 1.000) |
| Mapper/demapper round trip | {metrics['1.1']['roundtrip_ok']} |
| H_hat vs FFT(h): MSE / predicted noise floor (30 dB) | {v['mse_over_floor']:.2f} (1.0 = exactly at the floor) |
| Median relative error at 30 dB | {v['median_rel_err']:.3%} |
| Null subcarriers return NaN, never inf | {v['nulls_are_nan']} |
| EVM with prefix / without / delay > prefix | {' / '.join(f'{e:.1f} dB' for e in metrics['1.6']['evm_db'].values())} |
| Estimation-error slope vs SNR (20 log10 of amplitude error) | {metrics['1.6_snr']['slope_db_per_db']:.2f} dB/dB (theory -1.00: error ~ SNR^-1/2) |
| 2-tap channel, delay D -> nulls across 64 bins | {', '.join(f'{d}->{n}' for d, n in metrics['1.6_nulls']['two_tap_nulls'])} |
"""
    write_metrics(BLOCK, metrics, md)
    return metrics


if __name__ == "__main__":
    run_all()
