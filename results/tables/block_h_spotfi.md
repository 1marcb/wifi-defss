## Block H -- SpotFi

| Check | Result |
|---|---|
| Single path at (25 deg, 70 ns): 2D peak | (25 deg, 70 ns); smoothed column == kron(a_ant, a_sub): True |
| Smoothed CSI matrix shape | [30, 32] (not 30 x 30) |
| Three paths, truth (deg, ns) [[-30.0, 20.0], [15.0, 65.0], [45.0, 119.99999999999999]] | 2D peaks [[-30.0, 20.0], [45.0, 120.0], [15.0, 65.0]] |
| Ambiguity resolution | same angle 20 deg, delays 30 & 90 ns: 1D (angle) -> [20.0, 35.2]; 2D -> [[20.0, 30.0], [20.0, 90.0]]<br>same delay 50 ns, angles -25 & 30 deg: 1D (delay) -> [50.0]; 2D -> [[-21.0, 50.0]]<br>same delay, (15 x 3) window + forward-backward: 1D (delay) -> [50.0]; 2D -> [[30.0, 50.0], [-25.0, 50.0]] |
| Direct path via clustering + likelihood (strongest path is a reflection at -35.3 deg) | chosen 10.1 deg (truth 10 deg); earliest cluster: True |

### Checkpoint H -- real data

Real Intel 5300 CSI (Widar3.0 20181128), 20 recordings per receiver, angle in deg as
median (IQR). Uncalibrated: RF-chain phase offsets bias every column alike.

| Receiver | MUSIC dominant AoA | SpotFi direct path (15 x 2, as published) | SpotFi direct path (15 x 3 + FB) |
|---|---|---|---|
| r1 | -74.5 (2) | -54.0 (29) | -37.5 (77) |
| r2 | -12.9 (59) | -5.0 (5) | -12.5 (59) |
| r3 | +1.5 (100) | -40.3 (86) | -24.7 (75) |
| r4 | -61.0 (1) | -61.5 (4) | -63.5 (3) |
| r5 | -45.2 (1) | -42.0 (3) | +4.8 (19) |
| r6 | +65.5 (2) | +65.2 (15) | +62.8 (62) |

SpotFi (15 x 2) and MUSIC agree (within 6 deg, IQR < 10 deg) on receivers r4, r5.
The (15 x 3) + forward-backward window that fixed the same-delay ambiguity in simulation does not transfer: forward-backward
averaging assumes a conjugate-symmetric array, which uncalibrated RF-chain offsets break.
