## Block D -- conditioning (simulation)

| Check | Result |
|---|---|
| 17 Hz tone, irregular timing: FFT peak naive / after resampling | 18.32 Hz / 17.00 Hz |
| Hampel: outliers detected / injected (false alarms) | 38 / 38 (0) |
| RMSE vs outlier-free signal: dirty / median filter / Hampel | 0.414 / 0.101 / 0.018 |
| Static removal, best-subcarrier abs corr with true chest motion: mean / PCA / high-pass | 0.989 / 0.865 / 0.989 |
| Residual slow drift (std, 0.002-0.05 Hz): mean / PCA / high-pass | 1.85e-02 / 1.60e-02 / 4.89e-04 |
| Respiration band-pass settling time (10 periods of 0.15 Hz) | 67 s |
| Full chain: breathing rate recovered | 0.247 Hz (true 0.25) |
