## Block C -- phase sanitization (simulation)

RMS phase error (rad) against simulated ground truth, mean of 5 seeds, 300 packets,
30 subcarriers, STO std 3 samples + uniform PLL phase + CFO drift. Each method is
scored against the SAME method applied to the clean CSI; the last column scores
linear detrending against the raw clean phase to show the time of flight it destroys.
Random phase scores pi/sqrt(3) = 1.814.

| SNR (dB) | raw | linear (Listing 8.1 as printed) | linear (8.4-8.6, centred k) | linear (least squares) | conjugate | ratio | linear vs RAW clean (ToF lost) |
|---|---|---|---|---|---|---|---|
| 0 | 1.796 | 1.786 | 1.264 | 1.161 | 1.204 | 1.204 | 1.237 |
| 5 | 1.789 | 1.744 | 0.496 | 0.448 | 0.682 | 0.682 | 0.670 |
| 10 | 1.790 | 1.761 | 0.222 | 0.206 | 0.343 | 0.343 | 0.544 |
| 15 | 1.800 | 1.749 | 0.122 | 0.114 | 0.188 | 0.188 | 0.516 |
| 20 | 1.796 | 1.760 | 0.069 | 0.064 | 0.105 | 0.105 | 0.507 |
| 25 | 1.796 | 1.766 | 0.039 | 0.036 | 0.059 | 0.059 | 0.504 |
| 30 | 1.788 | 1.758 | 0.022 | 0.020 | 0.033 | 0.033 | 0.504 |

Notes.
- Conjugate multiplication and the ratio have IDENTICAL phase by construction:
  angle(H1 H2*) = angle(H1 / H2). They differ only in amplitude (where the Moebius effect lives).
- Listing 8.1 as printed uses uncentred indices f = arange(K); its offset term then leaves a
  random per-packet constant (slope x mean(f)), so it barely beats raw phase. Centring k fixes it.
- At moderate SNR linear least squares scores lower than conj/ratio, but against a DIFFERENT
  target: it has also removed the true time of flight (last column: ~0.50 rad floor, never better).
  Conj/ratio combine the noise of two antennas, hence their ~sqrt(2)-larger residual.

Why linear "degrades first" (SNR 10 dB, varying the timing-offset spread):

| STO std (samples) | linear (least squares) | conjugate / ratio |
|---|---|---|
| 1 | 0.207 | 0.345 |
| 3 | 0.206 | 0.343 |
| 6 | 0.399 | 0.344 |
| 10 | 0.664 | 0.346 |

Shared clock (Step 1.15): max |impairment(ant 1) - impairment(ant 2)| = 5.6e-16

Moebius claim (Step 1.18), breathing 5 mm at 0.25 Hz, strong wall reflections (deep fades):
the dynamic phasor sweeps 36 deg; the CSI ratio sweeps a circular arc (fit residual
0.0004 % of the radius) that is 1.07x the source arc on the median
subcarrier and 1.11x on the best (min 1.04x). Across subcarriers,
log(arc gain) vs log(|S2|) correlation = -1.00: amplification happens where the
denominator antenna's static component is weak. Analytic sweep (|S2|/|a2| -> arc gain, best / median static phase):

| abs(S2)/abs(a2) | best | median |
|---|---|---|
| 1.1 | 8.12 | 0.10 |
| 1.25 | 6.08 | 0.23 |
| 1.5 | 4.25 | 0.40 |
| 2 | 2.82 | 0.61 |
| 3 | 1.95 | 0.81 |
| 5 | 1.48 | 0.93 |
| 10 | 1.22 | 0.98 |
| 30 | 1.07 | 1.00 |

Reading: the Moebius map CAN amplify a breathing arc (up to ~8x when the denominator's static
component is barely larger than its dynamic one), but for most static phases it compresses it
(median < 1), and in a static-dominated room (|S2|/|a2| ~ 10 here) the gain is ~1.1x. The
ratio's raw phase swing is still 1.89x a single antenna's (median subcarrier):
"amplification" is conditional on geometry, not a free lunch.
