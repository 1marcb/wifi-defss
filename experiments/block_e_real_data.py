"""Block E -- real data from public datasets (Chapter 10, Steps 1.24-1.27).

Checkpoint E: your simulation-validated pipeline runs end to end on a public
dataset WITHOUT MODIFICATION. This opens the hardware phases.

Requires SignFi in <data_dir>/signfi/ (see docs/datasets.md). The inter-packet
histogram (Step 1.26) needs timestamped captures: SignFi ships none, so it uses
Widar3.0 raw .dat files from <data_dir>/widar3/ when present.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from wifi_sensing.features import BANDS, condition, interpacket_intervals
from wifi_sensing.io import find_widar_files, load_signfi, load_widar_csi, signfi_path
from wifi_sensing.paths import data_dir
from wifi_sensing.sanitize import sanitize_conj, sanitize_linear_lstsq, sanitize_ratio

from .common import banner, save, write_metrics

BLOCK = "block_e_real_data"


def data_status() -> dict:
    sp = signfi_path("lab_276_dl")
    widar = find_widar_files("dat")
    return dict(signfi=sp.exists(), signfi_path=str(sp), widar_dat_files=len(widar), data_dir=str(data_dir()))


def step_1_24_load(path=None):
    """Download SignFi and parse it through the io/ layer."""
    d = load_signfi(path)
    return d, dict(csi_shape=list(d.csi.shape), csi_var=d.csi_var, label_var=d.label_var,
                   n_classes=int(np.unique(d.labels).size), source=d.source)


def step_1_25_first_look(d, inst: int = 0):
    """Real amplitude and raw phase -- compare against the simulated scribble (Step 1.14)."""
    csi = d.csi[inst]                                            # (200, 30, 3)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.3))
    axs[0].plot(np.abs(csi[:5, :, 0]).T)
    axs[0].set(xlabel="subcarrier", ylabel="|CSI|", title="Step 1.25: real amplitude, 5 packets")
    axs[1].plot(np.unwrap(np.angle(csi[:20, :, 0]), axis=1).T, lw=0.8)
    axs[1].set(xlabel="subcarrier", ylabel="unwrapped phase", title="real raw phase, 20 packets: the scribble")
    axs[2].plot(np.angle(sanitize_conj(csi[:20])[:, :, 0]).T, lw=0.8)
    axs[2].set(xlabel="subcarrier", ylabel="phase", title="after conjugate multiplication (ant 1 x ant 2*)")
    power = np.mean(np.abs(d.csi[:50, :, :, 0]) ** 2, axis=(0, 1))
    dead = np.where(power < 0.01 * power.max())[0].tolist()
    slopes = np.polyfit(np.arange(30), np.unwrap(np.angle(csi[:20, :, 0]), axis=1).T, 1)[0]
    return fig, dict(dead_subcarriers=dead, raw_slope_std=float(np.std(slopes)))


def step_1_26_interpacket(max_files: int = 20):
    """Inter-packet interval histogram from timestamped real captures (Widar3.0 .dat)."""
    files = find_widar_files("dat")[:max_files]
    if not files:
        return None, dict(status="no timestamped captures; SignFi has no per-packet timestamps. "
                                 "Add Widar3.0 .dat files to rerun this step.")
    iv = []
    for f in files:
        try:
            iv.append(interpacket_intervals(load_widar_csi(f).timestamps))
        except ValueError:
            continue
    iv = np.concatenate(iv) * 1000
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(iv[iv < np.percentile(iv, 99.5)], bins=100)
    ax.set(xlabel="inter-packet interval (ms)", ylabel="count", title="Step 1.26: real packet timing (Widar3.0)")
    return fig, dict(files=len(files), median_ms=float(np.median(iv)), p5_ms=float(np.percentile(iv, 5)),
                     p95_ms=float(np.percentile(iv, 95)), max_ms=float(iv.max()))


def step_1_27_pipeline(d, n_instances: int = 50):
    """Blocks C and D on real data, unchanged: sanitize -> condition -> four-panel figure."""
    fs = d.fs
    t = np.arange(d.csi.shape[1]) / fs                           # nominal 5 ms grid (no timestamps shipped)
    errs = 0
    for i in range(min(n_instances, d.csi.shape[0])):
        csi = d.csi[i].astype(complex)
        q = sanitize_ratio(csi)
        _ = sanitize_linear_lstsq(csi[:, :, 0])
        try:
            condition(q, t, fs_target=fs, band=BANDS["fine_gesture"]["band"], hampel_window=7)
        except Exception:                                        # noqa: BLE001 -- count failures, report them
            errs += 1
    st = condition(sanitize_ratio(d.csi[0].astype(complex)), t, fs_target=fs, band=BANDS["fine_gesture"]["band"],
                   hampel_window=7, return_stages=True)
    k = int(np.argmax(np.var(st.bandpassed, axis=0)))
    fig, axs = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
    for ax, (lab, x) in zip(axs, [("raw |q|", st.raw), ("Hampel", st.hampel), ("static removed", st.static_removed),
                                  ("band-passed 2-60 Hz", st.bandpassed)]):
        ax.plot(st.t, x[:, k], lw=0.8)
        ax.set(title=lab)
    fig.suptitle("Step 1.27: the simulation-validated chain on real SignFi CSI (CSI ratio, ant 1 / ant 2)")
    return fig, dict(instances_run=min(n_instances, d.csi.shape[0]), failures=errs)


def run_all():
    banner("Block E -- real data (Steps 1.24-1.27)")
    status = data_status()
    print("data:", status)
    m = {"status": status}
    fig, m["1.26"] = step_1_26_interpacket()
    if fig is not None:
        save(fig, BLOCK, "step_1_26_interpacket")
    if not status["signfi"]:
        msg = (f"SignFi not found at {status['signfi_path']}. Steps 1.24, 1.25 and 1.27 are code-complete and "
               "tested on a synthetic SignFi-format file (tests/test_io.py) but have NOT been run on real data. "
               "See docs/datasets.md, then rerun:  python -m experiments.block_e_real_data")
        print(msg)
        m["checkpoint_e"] = "PENDING: dataset not downloaded"
        write_metrics(BLOCK, m, f"## Block E -- real data\n\n**Pending.** {msg}\n")
        return m
    d, m["1.24"] = step_1_24_load()
    fig, m["1.25"] = step_1_25_first_look(d); save(fig, BLOCK, "step_1_25_first_look")
    fig, m["1.27"] = step_1_27_pipeline(d); save(fig, BLOCK, "step_1_27_real_pipeline")
    m["checkpoint_e"] = "PASSED" if m["1.27"]["failures"] == 0 else "FAILED"
    for k, v in m.items():
        print(k, v)
    md = f"""
## Block E -- real data (SignFi)

| Check | Result |
|---|---|
| Loaded | {m['1.24']['csi_shape']} from `{m['1.24']['csi_var']}`, {m['1.24']['n_classes']} classes |
| Dead subcarriers (antenna 1) | {m['1.25']['dead_subcarriers'] or 'none'} |
| Raw phase slope spread (rad/subcarrier, 20 packets) | {m['1.25']['raw_slope_std']:.3f} |
| Pipeline run unchanged on instances | {m['1.27']['instances_run']} ({m['1.27']['failures']} failures) |
| Checkpoint E | **{m['checkpoint_e']}** |
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
