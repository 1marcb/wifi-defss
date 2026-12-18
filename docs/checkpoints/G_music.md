# Checkpoint G -- MUSIC from first principles

**Status: passed (synthetic + real three-antenna CSI, 2026-12-18).** Checkpoint G is the
Phase 5 buy trigger. Notebook: `notebooks/checkpoint_G_music.ipynb`.
**Step 1.35 is yours: derive a(theta) on paper.**

![coherent sources and smoothing](../../results/figures/block_g_music/step_1_40_1_41_coherent_smoothing.png)

Synthetic:
- Three elements, sources at -20 and +35 deg: MUSIC peaks land on **-20.0 and 35.0 deg**;
  MDL and AIC both count 2 sources.
- At d = lambda the steering vectors for +30 and -30 deg are identical (difference 2e-15):
  spatial aliasing, the reason for d = lambda/2.
- Resolution (20 dB, 500 snapshots): MUSIC separates sources **4 deg** apart; the
  3-element beamformer needs ~50 deg (half-power beamwidth 36.2 deg).
- Coherent sources collapse the signal subspace to rank 1 (MUSIC returns -32 / 55 deg);
  forward-backward averaging restores -20 / 35 exactly. On an M = 6 array, forward-only
  subarray smoothing trades aperture (resolution 4 -> 6 deg).

Real (Widar3.0 20181128, six Intel 5300 receivers, 40 captures each, uncalibrated):

![real MUSIC](../../results/figures/block_g_music/step_1_42_real_widar.png)

- Dominant angle is stable on **four of six receivers** (IQR 1-4 deg: r1 -74, r4 -61,
  r5 -45, r6 +65 deg), and differs between receivers as their geometry does.
- r2 and r3 are bimodal (IQR 56 / 100 deg); MDL finds two sources on every capture, so two
  comparable paths swap places as the person moves -- "the strongest peak is not
  necessarily the direct path" (Section 12.9), in real data.
- Angles are uncalibrated: per-RF-chain phase offsets bias them (fixed in Phase 5).

**Subtleties found.** With 3 antennas and 2 coherent paths, forward-only subarray
smoothing leaves no noise subspace -- use forward-backward. But on *uncalibrated* hardware,
forward-backward's conjugate-symmetry assumption is broken, so the real-data estimator
uses the plain covariance.

**Be able to say:** every true steering vector is orthogonal to the noise subspace because
R is Hermitian; multipath reflections are coherent, which breaks the rank assumption.
