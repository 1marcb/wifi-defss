# Checkpoint C -- impairments and phase sanitization

**Status: passed (simulation).** Notebook: `notebooks/checkpoint_C_sanitize.ipynb`
Module: `src/wifi_sensing/sanitize/` (three methods, tested). Full table: `results/tables/block_c_sanitize.md`.

![benchmark](../../results/figures/block_c_sanitize/step_1_17_benchmark.png)

RMS phase error (rad) vs ground truth, 30 subcarriers, STO std 3 samples:

| SNR | raw | linear (least squares) | conjugate / ratio |
|---|---|---|---|
| 0 dB | 1.80 | 1.16 | 1.20 |
| 10 dB | 1.79 | 0.21 | 0.34 |
| 30 dB | 1.79 | 0.020 | 0.033 |

Findings worth more than the table:
1. **Listing 8.1 as printed does not work** (1.76 rad at 30 dB): it uses uncentred indices,
   so the offset term leaves a random per-packet constant. Centring k fixes it (0.022 rad).
2. **Conjugate multiplication and the ratio have identical phase** by construction;
   they differ only in amplitude.
3. **Why linear "degrades first":** at 10 dB, raising the timing-offset spread from 1 to 10
   samples takes linear detrending from 0.21 to 0.66 rad (unwrapping failures) while
   conj/ratio stay at 0.34 -- they cancel the ramp instead of estimating it.
4. **Linear detrending deletes time of flight:** scored against the raw clean phase it
   never gets below ~0.50 rad.
5. **The Moebius "amplification" is conditional.** The ratio's arc lies on a circle to
   10^-6, but its gain over the source arc tracks the denominator's static strength
   (correlation -1.00): up to ~8x when |S2| is barely above |a2|, below 1x for most static
   phases, and ~1.1x in a static-dominated room.

**Be able to say:** clock errors are shared by antennas on one card, so comparing antennas
cancels them -- and that is exactly why two ESP32 boards cannot be combined coherently.
