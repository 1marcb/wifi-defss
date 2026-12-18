"""Block E -- real data from public datasets (Chapter 10, Steps 1.24-1.27).

Checkpoint E: your simulation-validated pipeline runs end to end on a public
dataset WITHOUT MODIFICATION. This opens the hardware phases.

Data (docs/datasets.md):
  SignFi  <data_dir>/signfi/dataset_lab_276_dl.mat     (Step 1.24, as the book prescribes)
  Widar3  <data_dir>/widar3/20181128/user6/*.dat       (raw Intel 5300 captures with timestamps)

FINDING: SignFi's stored CSI fails the physical coherence check (adjacent-packet and
adjacent-subcarrier |CSI| correlation ~0.15, vs ~0.93 for Widar3.0's raw Intel 5300
captures parsed by io/intel5300.py). The loader reproduces the file's bytes exactly,
so the oddity is in the stored values. The pipeline still RUNS on SignFi, but
physics-based steps (MUSIC, SpotFi) use Widar3.0's raw CSI.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from wifi_sensing.features import BANDS, coherence_check, condition, interpacket_intervals
from wifi_sensing.io import find_widar_files, load_signfi, load_widar_csi, signfi_path
from wifi_sensing.paths import data_dir, display_path
from wifi_sensing.sanitize import sanitize_conj, sanitize_linear_lstsq, sanitize_ratio

from .common import banner, save, write_metrics

BLOCK = "block_e_real_data"
WIDAR_DATE = "20181128"


def data_status() -> dict:
    sp = signfi_path("lab_276_dl")
    widar = find_widar_files("dat", date=WIDAR_DATE)
    return dict(signfi=sp.exists(), widar_dat_files=len(widar), widar_date=WIDAR_DATE, data_dir=display_path(data_dir()))


def widar_sample(n: int = 12, receiver: int = 1):
    files = [f for f in find_widar_files("dat", date=WIDAR_DATE) if f.stem.endswith(f"-r{receiver}")]
    return [load_widar_csi(f) for f in files[:n]]


def step_1_24_load(path=None):
    """Download SignFi and parse it through the io/ layer."""
    d = load_signfi(path)
    return d, dict(csi_shape=list(d.csi.shape), csi_var=d.csi_var, label_var=d.label_var,
                   n_classes=int(np.unique(d.labels).size), source=display_path(d.source))


def step_1_25_first_look(d, widar_recs):
    """Real amplitude and raw phase vs the simulated scribble -- and the coherence check."""
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.4))
    rows = [("SignFi csid_lab", np.asarray(d.csi[0]))]
    if widar_recs:
        rows.append((f"Widar3.0 {WIDAR_DATE} raw (r1)", widar_recs[0].csi[:200]))
    for r, (name, csi) in enumerate(rows):
        axs[r, 0].plot(np.abs(csi[:5, :, 0]).T)
        axs[r, 0].set(xlabel="subcarrier", ylabel="|CSI|", title=f"{name}: amplitude, 5 packets")
        axs[r, 1].plot(np.unwrap(np.angle(csi[:20, :, 0]), axis=1).T, lw=0.8)
        axs[r, 1].set(xlabel="subcarrier", ylabel="unwrapped phase", title="raw phase, 20 packets")
        axs[r, 2].plot(np.angle(sanitize_conj(csi[:20])[:, :, 0]).T, lw=0.8)
        axs[r, 2].set(xlabel="subcarrier", ylabel="phase", title="after conjugate multiplication")
    fig.suptitle("Step 1.25: real CSI. Top: SignFi as stored. Bottom: Widar3.0 raw Intel 5300 (the expected scribble)")
    power = np.mean(np.abs(np.asarray(d.csi[:50, :, :, 0])) ** 2, axis=(0, 1))
    dead = np.where(power < 0.01 * power.max())[0].tolist()
    m = dict(dead_subcarriers_signfi=dead, coherence_signfi=coherence_check(np.asarray(d.csi[:50])))
    if widar_recs:
        m["coherence_widar"] = {k: float(np.mean([coherence_check(r.csi)[k] for r in widar_recs]))
                                for k in ("packets", "subcarriers", "physical")}
        ph = np.unwrap(np.angle(widar_recs[0].csi[:20, :, 0]), axis=1)
        m["widar_raw_slope_std_rad_per_subcarrier"] = float(np.std(np.polyfit(np.arange(30), ph.T, 1)[0]))
    return fig, m


def step_1_26_interpacket(max_files: int = 60):
    """Inter-packet interval histogram from timestamped real captures (Widar3.0 .dat)."""
    files = find_widar_files("dat", date=WIDAR_DATE)[:max_files]
    if not files:
        return None, dict(status="PENDING: no timestamped captures (SignFi has none; add Widar3.0 .dat files)")
    iv = np.concatenate([interpacket_intervals(load_widar_csi(f).timestamps) for f in files]) * 1000
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.hist(iv, bins=np.linspace(0, 4, 161))
    ax.set(xlabel="inter-packet interval (ms)", ylabel="count", yscale="log",
           title=f"Step 1.26: Widar3.0 packet timing ({len(files)} captures, nominal 1 ms)")
    return fig, dict(files=len(files), packets=int(iv.size + len(files)), median_ms=float(np.median(iv)),
                     p5_ms=float(np.percentile(iv, 5)), p95_ms=float(np.percentile(iv, 95)), max_ms=float(iv.max()),
                     frac_off_by_more_than_20pct=float(np.mean(np.abs(iv - 1.0) > 0.2)))


def _run_chain(csi, t, fs, band):
    """Blocks C + D, unchanged: CSI ratio (ant 1 / ant 2) -> resample -> Hampel -> PCA -> band-pass."""
    q = sanitize_ratio(csi.astype(complex))
    _ = sanitize_linear_lstsq(csi[:, :, 0].astype(complex))
    return condition(q, t, fs_target=fs, band=band, hampel_window=7, return_stages=True)


def step_1_27_pipeline(d, n_instances: int = 50):
    """The simulation-validated chain, unmodified, on SignFi and on Widar3.0 raw captures."""
    res = {}
    fails = 0
    for i in range(min(n_instances, d.csi.shape[0])):
        try:
            _run_chain(np.asarray(d.csi[i]), np.arange(d.csi.shape[1]) / d.fs, d.fs, BANDS["fine_gesture"]["band"])
        except Exception:                                        # noqa: BLE001 -- count failures, report them
            fails += 1
    res["signfi"] = dict(instances=min(n_instances, d.csi.shape[0]), failures=fails)

    files = find_widar_files("dat", date=WIDAR_DATE)[:n_instances]
    fails, st = 0, None
    for f in files:
        try:
            rec = load_widar_csi(f)                               # true timestamps -> real resampling
            st = _run_chain(rec.csi, rec.timestamps, 1000.0, (2.0, 60.0))
        except Exception:                                        # noqa: BLE001
            fails += 1
    res["widar"] = dict(recordings=len(files), failures=fails)
    fig = None
    if st is not None:
        k = int(np.argmax(np.var(st.bandpassed, axis=0)))
        fig, axs = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
        for ax, (lab, x) in zip(axs, [("raw |q| (resampled to 1 kHz)", st.raw), ("Hampel", st.hampel),
                                      ("static removed (PCA)", st.static_removed), ("band-passed 2-60 Hz", st.bandpassed)]):
            ax.plot(st.t, x[:, k], lw=0.8)
            ax.set(title=lab)
        axs[0].plot(st.t[st.outliers[:, k]], st.raw[st.outliers[:, k], k], "rx", ms=3)
        axs[-1].set_xlabel("time (s)")
        fig.suptitle(f"Step 1.27 / Checkpoint E: the chain on a real Widar3.0 gesture ({files[-1].name}), subcarrier {k}")
    return fig, res


def run_all():
    banner("Block E -- real data (Steps 1.24-1.27)")
    status = data_status()
    print("data:", status)
    m = {"status": status}
    fig, m["1.26"] = step_1_26_interpacket()
    if fig is not None:
        save(fig, BLOCK, "step_1_26_interpacket")
    if not status["signfi"]:
        msg = (f"SignFi not found in {status['data_dir']}\\signfi. Steps 1.24, 1.25 and 1.27 are code-complete and "
               "tested on synthetic SignFi-format files but have NOT been run on real data (docs/datasets.md).")
        print(msg)
        m["checkpoint_e"] = "PENDING: dataset not downloaded"
        write_metrics(BLOCK, m, f"## Block E -- real data\n\n**Pending.** {msg}\n")
        return m
    d, m["1.24"] = step_1_24_load()
    recs = widar_sample() if status["widar_dat_files"] else []
    fig, m["1.25"] = step_1_25_first_look(d, recs); save(fig, BLOCK, "step_1_25_first_look")
    fig, m["1.27"] = step_1_27_pipeline(d)
    if fig is not None:
        save(fig, BLOCK, "step_1_27_real_pipeline")
    w = m["1.27"]["widar"]
    coherent = m["1.25"].get("coherence_widar", {}).get("physical", 0) == 1.0
    m["checkpoint_e"] = ("PASSED" if (w["recordings"] and w["failures"] == 0 and coherent
                                       and m["1.27"]["signfi"]["failures"] == 0) else "NOT PASSED")
    for k, v in m.items():
        print(k, v)
    cs, cw, iv = m["1.25"]["coherence_signfi"], m["1.25"].get("coherence_widar", {}), m["1.26"]
    md = f"""
## Block E -- real data (SignFi + Widar3.0 {WIDAR_DATE})

| Check | Result |
|---|---|
| SignFi loaded | {m['1.24']['csi_shape']} from `{m['1.24']['csi_var']}`, {m['1.24']['n_classes']} classes |
| Coherence: adjacent-packet / adjacent-subcarrier abs(CSI) correlation, SignFi as stored | {cs['packets']:.3f} / {cs['subcarriers']:.3f} -- **not a physical channel** |
| Same check, Widar3.0 raw Intel 5300 (io/intel5300.py) | {cw.get('packets', float('nan')):.3f} / {cw.get('subcarriers', float('nan')):.3f} -- physical |
| Widar raw phase slope spread, 20 packets | {m['1.25'].get('widar_raw_slope_std_rad_per_subcarrier', float('nan')):.3f} rad/subcarrier (the scribble, Eq. 8.3) |
| Packet timing (Step 1.26), {iv.get('files', 0)} Widar captures | median {iv.get('median_ms', float('nan')):.3f} ms, 5-95 % {iv.get('p5_ms', float('nan')):.3f}-{iv.get('p95_ms', float('nan')):.3f} ms, max {iv.get('max_ms', float('nan')):.1f} ms; {100 * iv.get('frac_off_by_more_than_20pct', float('nan')):.1f} % of intervals off by >20 % |
| Chain run unchanged: SignFi instances / failures | {m['1.27']['signfi']['instances']} / {m['1.27']['signfi']['failures']} |
| Chain run unchanged: Widar recordings (true timestamps) / failures | {w['recordings']} / {w['failures']} |
| Checkpoint E | **{m['checkpoint_e']}** |

SignFi's values are reproduced byte-for-byte by the loader (checked against a raw MAT-v5
decode), so the incoherence is in the stored data; the values cluster near multiples of 32
in units of half the per-packet scale, consistent with a bit-misaligned unpacking upstream
(unconfirmed). Classification on SignFi still works (a fixed distortion is learnable), but
MUSIC/SpotFi on real data use Widar3.0's raw captures.
"""
    write_metrics(BLOCK, m, md)
    return m


if __name__ == "__main__":
    run_all()
