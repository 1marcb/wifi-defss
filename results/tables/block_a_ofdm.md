## Block A -- OFDM (simulation)

| Check | Result |
|---|---|
| 16-QAM average power | 1.002 (target 1.000) |
| Mapper/demapper round trip | True |
| H_hat vs FFT(h): MSE / predicted noise floor (30 dB) | 1.15 (1.0 = exactly at the floor) |
| Median relative error at 30 dB | 2.873% |
| Null subcarriers return NaN, never inf | True |
| EVM with prefix / without / delay > prefix | -29.1 dB / -10.7 dB / -13.2 dB |
| Estimation-error slope vs SNR (20 log10 of amplitude error) | -0.99 dB/dB (theory -1.00: error ~ SNR^-1/2) |
| 2-tap channel, delay D -> nulls across 64 bins | 1->1, 2->2, 3->3, 4->4, 5->5, 6->6, 7->7, 8->8, 9->9, 10->10 |
