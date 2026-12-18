# Phase 1 tracker -- all 47 steps

Status key: **done** = implemented, run, and asserted in `tests/` against ground truth ·
**ready** = implemented and tested on synthetic files in the real format, waiting for the
dataset (see `datasets.md`) · **you** = must be done by you (on paper / by hand).

Results for every step: `results/PHASE1_RESULTS.md`. Figures: `results/figures/<block>/`.
Checkpoint notes: `docs/checkpoints/`.

## Block A -- OFDM and the origin of CSI (Ch. 6) -- `sim/` -- Checkpoint A: **passed**

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.1 | 16-QAM mapper, constellation | done | `sim/modulation.py` | `test_step_1_1_*` |
| 1.2 | OFDM transmitter: IFFT + cyclic prefix | done | `sim/ofdm.py:ofdm_tx` | `test_step_1_2_*` |
| 1.3 | Multipath tapped delay line + AWGN | done | `sim/channel.py` | (used by 1.5) |
| 1.4 | Receiver: strip CP, FFT, divide -> first CSI | done | `sim/ofdm.py:ofdm_rx, ls_channel_estimate` | `test_step_1_5_*` |
| 1.5 | Validate H_hat vs FFT(h) at the noise floor | done | `experiments/block_a_ofdm.py` | `test_step_1_5_error_sits_at_the_noise_floor` |
| 1.6 | Break it: no CP, delay > CP; SNR sweep; nulls | done | `experiments/block_a_ofdm.py` | `test_step_1_6_*` |

## Block B -- geometry and Fresnel zones (Ch. 7) -- `sim/geometry.py` -- Checkpoint B: **passed**

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.7 | Bistatic path length | done | `path_length` | `test_step_1_7_*`, `test_bistatic_factor_*` |
| 1.8 | CSI from geometry | done | `csi_from_geometry` | `test_step_1_8_*` |
| 1.9 | Perpendicular walk, waterfall, count fringes | done | `count_fringes` | `test_step_1_10_*` |
| 1.10 | Fringes == lambda/2 path changes | done | `expected_fringes` | `test_step_1_10_*` |
| 1.11 | Room sensitivity map | done | `sensitivity_map` | `test_step_1_11_*` |
| 1.12 | Breathing 5 mm @ 0.25 Hz; blind spot | done | `breathing`, `experiments/block_b_geometry.py` | `test_step_1_12_*` |

## Block C -- impairments and phase sanitization (Ch. 8) -- `sanitize/` -- Checkpoint C: **passed**

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.13 | STO / PLL / CFO impairments | done | `sim/impairments.py:add_impairments` | `test_step_1_14_*` |
| 1.14 | Raw-phase scribble, 20 packets | done | `experiments/block_c_sanitize.py` | `test_step_1_14_*` |
| 1.15 | Two antennas sharing a clock | done | `sim/array_sim.py` | `test_step_1_15_*` |
| 1.16 | Linear detrending, conjugate mult., CSI ratio | done | `sanitize/linear.py, conjugate.py, ratio.py` | `test_step_1_16_*` |
| 1.17 | RMS phase error vs SNR table | done | `sanitize/metrics.py:phase_rmse` | -- (table in results) |
| 1.18 | Moebius claim: ratio arc vs single antenna | done | `sanitize/metrics.py:mobius_amplification` | `test_step_1_18_*` |

## Block D -- conditioning and filtering (Ch. 9) -- `features/` -- Checkpoint D: **passed**

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.19 | Uniform resampling | done | `features/resample.py` | `test_step_1_19_*` |
| 1.20 | Hampel filter | done | `features/hampel.py` | `test_step_1_20_*`, `test_hampel_*` |
| 1.21 | Mean / PCA / high-pass static removal | done | `features/static_removal.py` | `test_step_1_21_*` |
| 1.22 | Butterworth band-passes, plot responses | done | `features/filters.py` | `test_step_1_22_*` |
| 1.23 | Full chain as one function | done | `features/conditioning.py:condition` | `test_step_1_23_*` |

## Block E -- real data (Ch. 10) -- `io/` -- Checkpoint E: **passed** (SignFi + Widar3.0)

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.24 | Download SignFi, parse via io/ | done | `io/signfi.py`, `io/matfile.py` | `test_signfi_*` (v7, v7.3, cache) |
| 1.25 | Real amplitude and raw phase vs simulation | done (SignFi fails coherence check) | `features/conditioning.py:coherence_check` | -- |
| 1.26 | Inter-packet interval histogram | done (Widar3.0) | `io/intel5300.py`, `io/widar.py` | `test_intel5300_*`, `test_intel_timestamp_*` |
| 1.27 | Run Blocks C + D on real data | done (0 failures, both datasets) | `experiments/block_e_real_data.py` | -- |

## Block F -- Doppler and classification (Ch. 11) -- Checkpoint F: **passed** (simulation + real Widar3.0)

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.28 | STFT with configurable window/overlap | done | `features/stft.py` | `test_step_1_28_*` (== scipy) |
| 1.29 | Doppler spectrogram, subcarrier averaging | done | `features/doppler.py:dfs_profile, dfs_pipeline` | `test_step_1_29_*` |
| 1.30 | Averaging gain ~ sqrt(K) | done | `features/doppler.py:deflection_snr` | `test_step_1_30_*` |
| 1.31 | Validate vs Widar3.0 DFS | done (vs port of authors' code; shipped DFS only on their FTP) | `features/doppler.py:widar_reference_dfs` | `test_widar_reference_dfs_*` |
| 1.32 | Feature extractor | done | `features/activity_features.py` | `test_step_1_32_*` |
| 1.33 | SVM + random forest, confusion matrices | done (simulated + real) | `models/classifiers.py` | `test_all_five_splits_*` |
| 1.34 | All five splits in one table | done (simulated; real: 4 splits possible from one date) | `models/evaluation.py` | `test_step_1_34_*` |

## Block G -- MUSIC (Ch. 12) -- `array/` -- Checkpoint G: **passed** (synthetic + real)

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.35 | Derive the steering vector ON PAPER | **you** (numerical check done) | `array/steering.py` | `test_step_1_35_*` |
| 1.36 | Three-element array, known angles | done | `sim/array_sim.py:ula_snapshots` | `test_step_1_38_*` |
| 1.37 | Covariance, eigendecomposition, pseudo-spectrum | done | `array/music.py` | `test_step_1_38_*`, `test_mdl_*` |
| 1.38 | Peaks land on the chosen angles | done | `array/music.py:find_doa_peaks` | `test_step_1_38_*` |
| 1.39 | SNR / snapshot / resolution characterisation | done | `experiments/block_g_music.py` | `test_step_1_39_*` |
| 1.40 | Coherent sources break MUSIC | done | `sim/array_sim.py` (coherent=True) | `test_step_1_40_*` |
| 1.41 | Spatial + forward-backward smoothing | done | `array/smoothing.py` | `test_step_1_40_*`, `test_step_1_41_*` |
| 1.42 | MUSIC on real three-antenna CSI | done (Widar3.0; 4/6 receivers stable) | `experiments/block_g_music.py:step_1_42_real` | -- |

## Block H -- SpotFi (Ch. 13) -- `array/spotfi.py` -- Checkpoint H: **passed** (synthetic + real)

| Step | What | Status | Code | Test |
|---|---|---|---|---|
| 1.43 | Joint steering vector (Kronecker) | done | `joint_steering_vector` | `test_step_1_43_*` |
| 1.44 | Smoothed CSI matrix is 30 x 32 | done | `spotfi_smoothed_matrix` | `test_step_1_44_*` |
| 1.45 | 2D MUSIC heatmap | done | `spotfi_music` | `test_step_1_45_*` |
| 1.46 | Ambiguity resolution (both directions) | done | `spotfi_music(..., n_ant_win=3, forward_backward=True)` | `test_step_1_46_*` |
| 1.47 | Peak clustering + direct-path likelihood | done | `cluster_peaks`, `direct_path_likelihood` | `test_step_1_47_*` |
| CP-H | 2D heatmap from real Intel 5300 CSI | done (Widar3.0; agrees with MUSIC on r4, r5) | `experiments/block_h_spotfi.py:step_real_heatmap` | -- |

## What is left to finish Phase 1

1. Step 1.35 on paper (derive the steering vector yourself), then the Chapter 14
   self-assessment questions without notes (`docs/checkpoints/exit_gate.md`).
2. Optional depth: download a multi-user Widar3.0 date (e.g. 20181109) for leave-one-user-out on
   real data; check MATLAB campus access for the `matlab/` cross-checks.
