# Checkpoint E -- real data

**Status: passed (2026-12-18).** The simulation-validated chain (CSI ratio -> resample ->
Hampel -> PCA -> band-pass) ran unchanged on 50 SignFi instances and on 50 Widar3.0 raw
Intel 5300 captures (resampled from their true timestamps) with **zero failures**.
Notebook: `notebooks/checkpoint_E_real_data.ipynb`

![first look](../../results/figures/block_e_real_data/step_1_25_first_look.png)

- **Widar3.0 raw phase is the textbook scribble** (Eq. 8.3): twenty packets, twenty slopes
  and intercepts. After conjugate multiplication all twenty collapse onto one curve --
  Chapter 8 working on real hardware data.
- **Packet timing is not uniform** (Step 1.26): nominal 1 ms, 5-95 % range 0.90-1.13 ms,
  gaps up to 6.9 ms; 6.5 % of intervals are more than 20 % off. Resampling is necessary.
- **SignFi's stored CSI is not a physical channel.** Adjacent-packet / adjacent-subcarrier
  |CSI| correlation is 0.22 / 0.23, against 0.77 / 0.81 for Widar3.0. I verified the loader
  reproduces the file's bytes exactly and that no axis re-ordering fixes it. The values
  cluster near multiples of 32 (half-scale units), consistent with a bit-misaligned
  unpacking upstream -- unconfirmed. SignFi remains fine for classification; physics-based
  steps use Widar3.0.
- **Tooling lesson:** CSIKit crashes on Intel 5300 files under NumPy 2 (it relies on
  `np.int8()` wrapping out-of-range integers). Replaced by `io/intel5300.py`, a vectorised
  port of the CSI Tool's `read_bfee.c` / `get_scaled_csi.m`, tested bit-exact against an
  encoder of the format (26 ms per capture).

**What was uglier than the simulation:** the dataset itself. "The pipeline ran" is not the
same as "the data are right" -- the coherence check, not the pass/fail of the code, caught it.
