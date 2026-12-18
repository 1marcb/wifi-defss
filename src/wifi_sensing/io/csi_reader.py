"""Capture files (.dat, .pcap, ...) through CSIKit -> the project's (T, K, M) convention.

CSIKit parses Intel 5300 (Linux 802.11n CSI Tool .dat), Atheros, Nexmon pcap,
ESP32, FeitCSI and PicoScenes behind one API (Section 3.9). Building against it
now means Phase 1 code runs unchanged on Phase 3+ captures.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

INTEL_TIMESTAMP_PERIOD_S = 2**32 * 1e-6    # timestamp_low is a 32-bit microsecond counter (~71.6 min)


@dataclass
class CSIRecording:
    csi: np.ndarray                  # (T, K, M) complex
    timestamps: np.ndarray           # (T,) seconds, strictly increasing
    meta: dict = field(default_factory=dict)


def unwrap_counter(ts: np.ndarray, period: float) -> np.ndarray:
    """Undo wrap-around of a free-running counter (negative jumps of ~one period)."""
    ts = np.asarray(ts, float)
    jumps = np.diff(ts) < -period / 2
    return ts + period * np.concatenate([[0], np.cumsum(jumps)])


def clean_timestamps(csi: np.ndarray, ts: np.ndarray):
    """Sort by time and drop duplicate timestamps (resampling needs strictly increasing times)."""
    order = np.argsort(ts, kind="stable")
    ts, csi = ts[order], csi[order]
    keep = np.concatenate([[True], np.diff(ts) > 0])
    return csi[keep], ts[keep]


def load_csi(path, tx_stream: int = 0, scaled: bool = True) -> CSIRecording:
    """Read a capture. Returns CSI as (T, K, M_rx) for one transmit stream.

    Intel 5300 .dat files use our own parser (io/intel5300.py); everything else
    goes through CSIKit. Frames whose matrix shape differs from the most common
    shape (e.g. the receiver briefly reported fewer antennas) are dropped.
    """
    if Path(path).suffix.lower() == ".dat":
        from .intel5300 import load_intel5300

        csi, ts, meta = load_intel5300(path, tx_stream=tx_stream, scaled=scaled)
        ts = unwrap_counter(ts, INTEL_TIMESTAMP_PERIOD_S)
        csi, ts = clean_timestamps(csi, ts)
        meta.update(source=str(path), reader="intel5300 (wifi_sensing)")
        return CSIRecording(csi, ts, meta)

    from CSIKit.reader import get_reader

    path = str(Path(path))
    reader = get_reader(path)
    data = reader.read_file(path, scaled=scaled)
    if not data.frames:
        raise ValueError(f"{path}: no CSI frames (empty capture?)")

    mats = [np.asarray(fr.csi_matrix) for fr in data.frames]
    common = Counter(m.shape for m in mats).most_common(1)[0][0]
    keep = [i for i, m in enumerate(mats) if m.shape == common]
    arr = np.stack([mats[i] for i in keep])          # (T, K) | (T, K, rx) | (T, K, rx, tx)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    elif arr.ndim == 4:
        arr = arr[:, :, :, tx_stream]
    ts = np.asarray(data.timestamps, float)[keep]
    if reader.__class__.__name__ == "IWLBeamformReader":
        ts = unwrap_counter(ts, INTEL_TIMESTAMP_PERIOD_S)
    csi, ts = clean_timestamps(arr.astype(complex), ts)
    meta = dict(source=path, reader=reader.__class__.__name__, chipset=getattr(data, "chipset", ""),
                dropped_shape_mismatch=len(mats) - len(keep), frame_shape=common)
    return CSIRecording(csi, ts, meta)
