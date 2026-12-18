"""Intel 5300 (Linux 802.11n CSI Tool) .dat reader -- a NumPy port of read_bfee.c,
read_bf_file.m and get_scaled_csi.m.

Why our own parser: CSIKit's Intel reader relies on np.int8(x) silently wrapping
out-of-range integers, which NumPy >= 2 refuses (OverflowError). Here the 8-bit
two's-complement step is explicit, and the unpacking is vectorised over packets.

File format: a stream of records [2-byte big-endian length L][1-byte code][L-1 bytes].
Code 0xBB (187) is a beamforming-feedback (CSI) record:

    bytes 0-3   timestamp_low (uint32 LE, microseconds, wraps every ~71.6 min)
    bytes 4-5   bfee_count
    byte  8     Nrx           byte 9  Ntx
    bytes 10-12 rssi_a/b/c    byte 13 noise (int8)    byte 14 agc
    byte  15    antenna_sel (RX permutation)
    bytes 16-17 len           bytes 18-19 rate_n_flags
    bytes 20..  CSI bitstream

The bitstream: for each of 30 subcarriers, skip 3 bits, then for each of Nrx*Ntx
pairs an 8-bit real and an 8-bit imaginary value. Value (i, j) therefore starts at
bit 3(i+1) + 16(i*Nrx*Ntx + j), which is NOT byte aligned:

    real = low 8 bits of (p[b] >> r) | (p[b+1] << (8 - r)),   b = bit // 8, r = bit % 8
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BFEE_CODE = 0xBB
N_SUBCARRIERS = 30


@dataclass
class IntelTrace:
    csi: np.ndarray            # (P, Ntx, Nrx, 30) complex, raw integers (unscaled), RX permutation applied
    timestamp_low: np.ndarray  # (P,) uint32 microseconds
    rssi: np.ndarray           # (P, 3) rssi_a, rssi_b, rssi_c
    noise: np.ndarray          # (P,) int8 dBm (-127 = unknown)
    agc: np.ndarray            # (P,)
    n_rx: int
    n_tx: int


def _records(buf: bytes):
    """Yield (code, payload_offset, payload_len) for every record in the file."""
    off, n = 0, len(buf)
    while off + 3 <= n:
        field_len = (buf[off] << 8) | buf[off + 1]
        code = buf[off + 2]
        start = off + 3
        end = off + 2 + field_len
        if field_len < 1 or end > n:              # truncated last record
            break
        yield code, start, field_len - 1
        off = end


def unpack_csi_bits(payload: np.ndarray, n_rx: int, n_tx: int) -> np.ndarray:
    """payload: (P, nbytes) uint8 -> complex (P, 30, Nrx*Ntx) of signed 8-bit values."""
    nn = n_rx * n_tx
    i = np.arange(N_SUBCARRIERS)[:, None]
    j = np.arange(nn)[None, :]
    bit = 3 * (i + 1) + 16 * (i * nn + j)                       # (30, nn) start bit of each real part
    b, r = bit // 8, (bit % 8).astype(np.uint16)
    p = np.pad(payload, ((0, 0), (0, 3))).astype(np.uint16)     # guard bytes for b+2
    real = ((p[:, b] >> r) | (p[:, b + 1] << (8 - r))) & 0xFF
    imag = ((p[:, b + 1] >> r) | (p[:, b + 2] << (8 - r))) & 0xFF
    to_signed = lambda v: v.astype(np.uint8).view(np.int8).astype(float)  # noqa: E731
    return to_signed(real) + 1j * to_signed(imag)


def read_bf_file(path) -> IntelTrace:
    """Parse every CSI record of the most common (Nrx, Ntx) shape in a .dat file."""
    buf = Path(path).read_bytes()
    recs = [(s, ln) for code, s, ln in _records(buf) if code == BFEE_CODE and ln >= 20]
    if not recs:
        raise ValueError(f"{path}: no Intel 5300 CSI records")
    hdr = np.frombuffer(buf, np.uint8)
    starts = np.array([s for s, _ in recs])
    h = hdr[starts[:, None] + np.arange(20)[None, :]].astype(np.int64)      # (P, 20) headers
    n_rx_all, n_tx_all = h[:, 8], h[:, 9]
    shapes, counts = np.unique(np.stack([n_rx_all, n_tx_all], 1), axis=0, return_counts=True)
    n_rx, n_tx = (int(v) for v in shapes[np.argmax(counts)])
    calc_len = (N_SUBCARRIERS * (n_rx * n_tx * 16 + 3) + 7) // 8
    length = h[:, 16] | (h[:, 17] << 8)
    keep = (n_rx_all == n_rx) & (n_tx_all == n_tx) & (length == calc_len)
    h, starts = h[keep], starts[keep]
    payload = hdr[starts[:, None] + 20 + np.arange(calc_len)[None, :]]       # (P, calc_len)
    vals = unpack_csi_bits(payload, n_rx, n_tx)                               # (P, 30, nn), j = tx + Ntx*rx
    csi = vals.reshape(-1, N_SUBCARRIERS, n_rx, n_tx).transpose(0, 3, 2, 1)   # (P, Ntx, Nrx, 30)
    # RX antenna permutation (read_bf_file.m): csi(:, perm(1:Nrx), :) = csi(:, 1:Nrx, :)
    sel = h[:, 15]
    perm = np.stack([sel & 3, (sel >> 2) & 3, (sel >> 4) & 3], 1)[:, :n_rx]
    if n_rx > 1 and np.all(np.sort(perm, 1) == np.arange(n_rx)):
        out = np.empty_like(csi)
        rows = np.arange(len(csi))[:, None]
        out[rows, :, perm, :] = csi.transpose(0, 2, 1, 3)
        csi = out
    ts = (h[:, 0] | (h[:, 1] << 8) | (h[:, 2] << 16) | (h[:, 3] << 24)).astype(np.uint32)
    noise = h[:, 13].astype(np.uint8).view(np.int8)
    return IntelTrace(csi, ts, h[:, 10:13], noise, h[:, 14], n_rx, n_tx)


def _dbinv(x):
    return 10.0 ** (np.asarray(x, float) / 10.0)


def get_scaled_csi(tr: IntelTrace) -> np.ndarray:
    """Port of get_scaled_csi.m: convert raw integers to channel units using RSSI, AGC and noise.

    Returns (P, Ntx, Nrx, 30) complex.
    """
    csi = tr.csi
    csi_pwr = np.sum(np.abs(csi) ** 2, axis=(1, 2, 3))
    rssi_mag = np.sum(np.where(tr.rssi != 0, _dbinv(tr.rssi), 0.0), axis=1)
    total_rss_db = 10 * np.log10(np.maximum(rssi_mag, 1e-30)) - 44 - tr.agc
    rssi_pwr = _dbinv(total_rss_db)
    scale = rssi_pwr / np.maximum(csi_pwr / N_SUBCARRIERS, 1e-30)
    noise_db = np.where(tr.noise == -127, -92, tr.noise).astype(float)
    total_noise = _dbinv(noise_db) + scale * (tr.n_rx * tr.n_tx)
    ret = csi * np.sqrt(scale / total_noise)[:, None, None, None]
    if tr.n_tx == 2:
        ret = ret * np.sqrt(2)
    elif tr.n_tx == 3:
        ret = ret * np.sqrt(_dbinv(4.5))
    return ret


def load_intel5300(path, tx_stream: int = 0, scaled: bool = True):
    """-> (csi (T, 30, Nrx) complex, timestamps (T,) seconds from start, meta)."""
    tr = read_bf_file(path)
    c = get_scaled_csi(tr) if scaled else tr.csi
    csi = np.transpose(c[:, tx_stream], (0, 2, 1))                            # (T, 30, Nrx)
    ts = tr.timestamp_low.astype(float) * 1e-6
    meta = dict(n_rx=tr.n_rx, n_tx=tr.n_tx, packets=len(ts))
    return csi, ts - ts[0], meta
