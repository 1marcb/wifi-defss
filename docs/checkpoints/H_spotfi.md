# Checkpoint H -- SpotFi joint angle and delay

**Status: synthetic passed; the real Intel 5300 heatmap (the checkpoint itself) pending SignFi.**
Notebook: `notebooks/checkpoint_H_spotfi.ipynb`

![2D heatmap](../../results/figures/block_h_spotfi/step_1_45_heatmap.png)

- Kronecker ordering verified on a single path: the 2D peak lands exactly on (25 deg, 70 ns).
- The smoothed CSI matrix is **30 x 32** (16 subcarrier shifts x 2 antenna shifts), not the
  30 x 30 the paper's text states.
- Three paths at (-30 deg, 20 ns), (15 deg, 65 ns), (45 deg, 120 ns) are all recovered.
- Direct path: over ten packets with timing offsets, the strongest path is deliberately a
  reflection (-35 deg); clustering + the likelihood of Eq. 13.5 still picks **10.1 deg**
  (truth 10 deg), the earliest and most stable cluster.

**Finding (refines the book's Step 1.46 expectation).** Same angle / different delays:
2D MUSIC separates them, 1D angle-only cannot. But same delay / different angles: the
standard (15 subcarrier x 2 antenna) window **cannot** separate them -- two distinct
2-element vectors span all of C^2, so every angle satisfies the MUSIC null on that delay
row. A (15 x 3) window with forward-backward averaging recovers -25 and 30 deg exactly.

To finish: with SignFi downloaded, `python -m experiments.block_h_spotfi` produces the
real-CSI heatmap (angles are uncalibrated: the Intel 5300's per-antenna phase offsets
bias them until Phase 5 calibration).

**Be able to say:** SpotFi uses delay only for likelihood weighting, never as a range,
because sanitisation removes the true time of flight along with the clock error.
