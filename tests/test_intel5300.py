"""Intel 5300 .dat parser: round trip through a bit-exact encoder of the CSI Tool format."""

import numpy as np

from wifi_sensing.io import load_csi
from wifi_sensing.io.intel5300 import get_scaled_csi, read_bf_file


def _encode_record(vals, n_rx, n_tx, ts, antenna_sel, rssi=(40, 38, 36), noise=-90, agc=30):
    """vals: (30, Nrx*Ntx) complex with int8 parts, j = tx + Ntx*rx (pre-permutation order)."""
    nn = n_rx * n_tx
    calc_len = (30 * (nn * 16 + 3) + 7) // 8
    bits = np.zeros(calc_len * 8 + 24, dtype=np.uint8)
    for i in range(30):
        for j in range(nn):
            start = 3 * (i + 1) + 16 * (i * nn + j)
            for off, v in [(0, int(vals[i, j].real)), (8, int(vals[i, j].imag))]:
                u = v & 0xFF
                for k in range(8):                       # LSB first, as the C reader expects
                    bits[start + off + k] = (u >> k) & 1
    payload = np.packbits(bits[: calc_len * 8].reshape(-1, 8)[:, ::-1]).tobytes()
    hdr = bytearray(20)
    hdr[0:4] = int(ts).to_bytes(4, "little")
    hdr[8], hdr[9] = n_rx, n_tx
    hdr[10:13] = bytes(rssi)
    hdr[13] = noise & 0xFF
    hdr[14] = agc
    hdr[15] = antenna_sel
    hdr[16:18] = calc_len.to_bytes(2, "little")
    body = bytes([0xBB]) + bytes(hdr) + payload
    return len(body).to_bytes(2, "big") + body


def test_intel5300_bitstream_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    n_rx, n_tx, P = 3, 1, 5
    sel = (2) | (0 << 2) | (1 << 4)                      # perm = [2, 0, 1]: physical antenna of each RF chain
    truth = rng.integers(-128, 128, (P, 30, n_rx * n_tx)) + 1j * rng.integers(-128, 128, (P, 30, n_rx * n_tx))
    blob = b""
    for p in range(P):
        blob += _encode_record(truth[p], n_rx, n_tx, ts=1000 * p + 7, antenna_sel=sel)
        blob += (4).to_bytes(2, "big") + bytes([0xC1, 1, 2, 3])          # a non-CSI record to skip
    f = tmp_path / "trace.dat"
    f.write_bytes(blob)

    tr = read_bf_file(f)
    assert tr.csi.shape == (P, 1, 3, 30)
    assert tr.timestamp_low.tolist() == [7, 1007, 2007, 3007, 4007]
    # RF chain k (pre-permutation column k) must land at physical antenna perm[k]
    perm = [2, 0, 1]
    for k in range(3):
        np.testing.assert_array_equal(tr.csi[:, 0, perm[k], :], truth[:, :, k])
    assert np.isfinite(get_scaled_csi(tr)).all()

    rec = load_csi(f)                                     # through the io/ front door
    assert rec.csi.shape == (P, 30, 3)
    np.testing.assert_allclose(np.diff(rec.timestamps), 1e-3)
