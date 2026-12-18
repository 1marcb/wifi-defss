# Checkpoint B -- geometry, Fresnel zones and blind spots

**Status: passed (simulation).** Notebook: `notebooks/checkpoint_B_geometry.ipynb`
Keep both figures: Step 3.17 overlays the measured room map on them.

![sensitivity map](../../results/figures/block_b_geometry/step_1_11.png)
![waterfall](../../results/figures/block_b_geometry/step_1_9-1_10.png)

- Walking 2.05 m of path change perpendicular to the link gives **79 fringes counted vs
  79.4 predicted** (one amplitude extremum per lambda/2).
- The sensitivity map shows the Fresnel ellipses without drawing them; along the bisector
  the blind spots repeat every **0.973 zones** (theory 1.000).
- Breathing (5 mm at 0.25 Hz) is recovered at exactly 0.250 Hz at a good spot; 21 cm away,
  at a zone boundary, the 0.25 Hz component drops **40 dB** and the spectral peak moves.

**Lessons the hard way.**
- The first sensitivity map was aliased (2.5 cm pixels vs ~3 cm zones): moire rings, not
  physics. The grid step must be well under lambda/8.
- The "~2 dx" bistatic factor is wrong near the link: on the bisector it is 0.25 at 25 cm,
  0.89 at 1 m, and only reaches 1.96 at 10 m. Compute Eq. 7.1; never assume.

**Be able to say:** motion across Fresnel zones is visible, motion along them is not, and a
person on a zone boundary is invisible to amplitude -- geometry, not code.
