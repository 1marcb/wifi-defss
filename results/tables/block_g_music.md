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
| Step 1.42 real three-antenna CSI | PENDING: SignFi not downloaded (docs/datasets.md) |
