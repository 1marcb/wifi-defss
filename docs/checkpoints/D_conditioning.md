# Checkpoint D -- denoising, static removal and filter design

**Status: passed (simulation).** Notebook: `notebooks/checkpoint_D_conditioning.ipynb`
Module: `src/wifi_sensing/features/` -- `condition()` is the whole chain in one call.

![four-panel](../../results/figures/block_d_conditioning/checkpoint_d_four_panel.png)

- A 17 Hz Doppler tone sampled with real-world timing jitter shows up at **18.32 Hz** in a
  naive FFT; after `resample_uniform` it is at 17.00 Hz.
- Hampel (window 11, 3 sigma) caught **38/38** injected outliers with no false alarms on
  that signal, and left 6x less error than a plain median filter, which smears real motion.
- Full chain on a 180 s breathing recording (irregular timing, outliers, drifting static
  path): breathing rate recovered at **0.247 Hz** (true 0.25).
- Every Table 9.1 band-pass is -3.0 dB at its corners and 0 dB mid-band (single pass);
  respiration needs ~67 s windows for the filter to settle.

**Lessons.**
- PCA "drop the first component" removed part of the breathing itself (correlation 0.86
  vs 0.99 for mean subtraction / high-pass): after mean-centring, the coherent breathing
  path *is* the first component. Look at the singular values before dropping anything.
- On pure noise, Hampel's false-alarm rate depends on its window: 6.8 % at 5 samples,
  2.8 % at 11, 1.0 % at 31. A MAD from 11 samples is a noisy sigma.

**Be able to say:** resample before you filter, Butterworth because the passband is flat,
second-order sections because low cutoffs are numerically fragile, sosfiltfilt for zero phase.
