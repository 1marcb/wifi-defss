# Checkpoint G -- MUSIC from first principles

**Status: synthetic passed; real three-antenna data (Step 1.42) pending SignFi.**
Checkpoint G is the Phase 5 buy trigger -- do not buy an antenna array before it fully passes.
Notebook: `notebooks/checkpoint_G_music.ipynb`. **Step 1.35 is yours: derive a(theta) on paper.**

![coherent sources and smoothing](../../results/figures/block_g_music/step_1_40_1_41_coherent_smoothing.png)

- Three elements, sources at -20 and +35 deg: MUSIC peaks land on **-20.0 and 35.0 deg**;
  MDL and AIC both count 2 sources.
- At d = lambda the steering vectors for +30 and -30 deg are identical (difference 2e-15):
  spatial aliasing, the reason for d = lambda/2.
- Resolution (20 dB, 500 snapshots): MUSIC separates sources **4 deg** apart; the
  3-element beamformer needs ~50 deg (half-power beamwidth 36.2 deg).
- Coherent sources (s2 = 0.8 e^{j1.1} s1) collapse the signal subspace to rank 1 and MUSIC
  returns -32 / 55 deg. Forward-backward averaging restores -20 / 35 exactly.
- On an M = 6 array, subarray smoothing trades aperture: forward-only (m = 4) loosens
  resolution from 4 to 6 deg; forward-backward (m = 5) keeps 4 deg.

**Subtlety the book glosses.** With only 3 antennas and 2 coherent paths, forward-only
subarray smoothing needs m = 2 subarrays, leaving m - L = 0 noise-subspace dimensions.
On a 3-element array the working remedy is pure forward-backward averaging.

(RMS errors of "0.000 deg" at high SNR are grid-limited: the scan grid is 0.25 deg.)

**Be able to say:** every true steering vector is orthogonal to the noise subspace because
R is Hermitian; multipath reflections are coherent, which breaks the rank assumption.
