## Block H -- SpotFi

| Check | Result |
|---|---|
| Single path at (25 deg, 70 ns): 2D peak | (25 deg, 70 ns); smoothed column == kron(a_ant, a_sub): True |
| Smoothed CSI matrix shape | [30, 32] (not 30 x 30) |
| Three paths, truth (deg, ns) [[-30.0, 20.0], [15.0, 65.0], [45.0, 119.99999999999999]] | 2D peaks [[-30.0, 20.0], [45.0, 120.0], [15.0, 65.0]] |
| Ambiguity resolution | same angle 20 deg, delays 30 & 90 ns: 1D (angle) -> [20.0, 35.2]; 2D -> [[20.0, 30.0], [20.0, 90.0]]<br>same delay 50 ns, angles -25 & 30 deg: 1D (delay) -> [50.0]; 2D -> [[-21.0, 50.0]]<br>same delay, (15 x 3) window + forward-backward: 1D (delay) -> [50.0]; 2D -> [[30.0, 50.0], [-25.0, 50.0]] |
| Direct path via clustering + likelihood (strongest path is a reflection at -35.3 deg) | chosen 10.1 deg (truth 10 deg); earliest cluster: True |
| Checkpoint H (real Intel 5300 CSI) | PENDING: SignFi (Intel 5300 CSI) not downloaded (docs/datasets.md) |
