## Block G -- MUSIC

| Check | Result |
|---|---|
| Phase step between elements at 30 deg, d = lambda/2 | -1.5708 rad (theory -1.5708) |
| Aliasing: max diff a(30) vs a(-30) at d = lambda / d = lambda/2 | 2.3e-15 (identical!) / 2.00 |
| Half-power beamwidth, M = 3 | 36.2 deg |
| Sources at -20 / +35 deg, 20 dB, T = 500: MUSIC peaks | [-20.000000000000004, 35.000000000000014] |
| Source count: MDL / AIC | 2 / 2 (true 2) |
| RMS error at -5 / 10 / 30 dB SNR (T = 200) | 2.25 / 0.25 / 0.000 deg |
| 50 % resolution separation: MUSIC vs Bartlett (beamwidth 36.2 deg) | 4 deg vs 50 deg |
| Coherent sources: rank of signal part / MUSIC peaks | 1 / [-32.25000000000001, 55.000000000000014] |
| Coherent + forward-backward (M = 3) peaks | [-20.000000000000004, 35.000000000000014] |
| M = 6 resolution thresholds (aperture traded) | uncorrelated, no smoothing (aperture 6): 4 deg; coherent, no smoothing: 30 deg; coherent, forward smoothing m=4 (aperture 4): 6 deg; coherent, forward-backward m=5 (aperture 5): 4 deg |
| Step 1.42 real three-antenna CSI | Widar3.0 raw, dominant AoA per receiver in deg (40 recordings each): r1 -74 (IQR 3), r2 -13 (IQR 56), r3 +16 (IQR 100), r4 -61 (IQR 1), r5 -45 (IQR 2), r6 +65 (IQR 4). MDL finds 2 sources on every recording; the unstable receivers likely see two comparable paths swapping. SignFi gives one fixed angle (-24, IQR 2) on every instance -- stable, but not evidence of physics given its failed coherence check. All angles uncalibrated (RF-chain offsets), lambda/2 spacing assumed. |
