# Checkpoint H -- SpotFi joint angle and delay

**Status: passed (synthetic + real Intel 5300 heatmap, 2026-12-18).**
Notebook: `notebooks/checkpoint_H_spotfi.ipynb`

![real heatmap](../../results/figures/block_h_spotfi/checkpoint_h_real_heatmap.png)

Synthetic:
- Kronecker ordering verified on a single path: the 2D peak lands exactly on (25 deg, 70 ns).
- The smoothed CSI matrix is **30 x 32**, not the 30 x 30 the paper's text states.
- Three paths at (-30 deg, 20 ns), (15 deg, 65 ns), (45 deg, 120 ns) are all recovered.
- Direct path: the strongest path is deliberately a reflection; clustering + Eq. 13.5 still
  picks **10.1 deg** (truth 10 deg), the earliest and most stable cluster.
- Same delay / different angles cannot be separated by the (15 x 2) window (two 2-element
  vectors span all of C^2); a (15 x 3) window + forward-backward recovers them -- in simulation.

Real (Widar3.0 20181128, 20 captures per receiver, 20 MHz so df ~ 625 kHz, uncalibrated):

| Receiver | MUSIC dominant AoA | SpotFi direct path (15 x 2) | SpotFi (15 x 3 + FB) |
|---|---|---|---|
| r4 | -61.0 (IQR 1) | **-61.5 (IQR 4)** | -63.5 (IQR 3) |
| r5 | -45.2 (IQR 1) | **-42.0 (IQR 3)** | +4.8 (IQR 19) |
| r6 | +65.5 (IQR 2) | +65.2 (IQR 15) | +62.8 (IQR 62) |
| r1 | -74.5 (IQR 2) | -54.0 (IQR 29) | -37.5 (IQR 77) |

- **Two independent methods agree** on r4 and r5 (within 3 deg); r6 agrees in median.
- The 2D spectrum is sharp in delay but smeared in angle: the published window keeps only
  two antennas of aperture.
- **Simulation fix that does not transfer:** the (15 x 3) + forward-backward window that
  solved the same-delay case synthetically is worse on 3 of 4 receivers. Forward-backward
  assumes a conjugate-symmetric array; uncalibrated RF-chain offsets break that. Another
  reason Phase 5 starts with calibration.

**Be able to say:** SpotFi uses delay only for likelihood weighting, never as a range,
because sanitisation removes the true time of flight along with the clock error.
