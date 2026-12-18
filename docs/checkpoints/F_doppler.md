# Checkpoint F -- Doppler and activity recognition

**Status: passed on simulated data; Widar3.0 validation (Step 1.31) and real-data splits pending.**
Notebook: `notebooks/checkpoint_F_doppler.ipynb`

![DFS of a walk](../../results/figures/block_f_doppler/step_1_29_dfs_walk.png)

Doppler pipeline (simulation, ground truth known):
- The hand-written STFT matches `scipy.signal.stft` exactly (max difference 0.0).
- A simulated walk's DFS ridge tracks the true Doppler -(1/lambda) dd/dt with **0.37 Hz
  median error** (1.56 Hz bins) and the correct sign 100 % of the time (CSI ratio).
- Averaging K subcarrier spectrograms improves detection SNR as **K^0.51** (theory sqrt K).
- The faint ridge at exactly **twice** the Doppler (~40 Hz when the torso is at 20 Hz) is
  the CSI ratio's second-order term: q = (S1 + a1 z)/(S2 + a2 z) expands into z^2 terms.
  That is the "nonlinearity" cost Section 8.5 lists for the ratio method, visible in data.

Activity recognition on the SIMULATED domain-structured dataset (6 classes incl. empty
room; 3 users x 3 rooms x 4 orientations x 2 sessions; 1,728 windows; 22 features):

| Split | SVM | Random forest |
|---|---|---|
| Random over frames (leaky) | 86.4 ± 2.5 % | 89.3 ± 1.3 % |
| Leave-one-session-out | 82.6 ± 2.4 % | 81.4 ± 3.4 % |
| Leave-one-user-out | 70.6 ± 3.9 % | 65.4 ± 6.1 % |
| Leave-one-room-out | 74.9 ± 4.7 % | 73.0 ± 5.0 % |
| Leave-one-orientation-out | 74.7 ± 12.3 % | 70.2 ± 13.0 % |

**The gap is the result.** Most cross-domain errors are physics: when the person faces a
direction that moves the hand along a Fresnel ellipse, a single link sees almost no
Doppler (push-pull mistaken for "empty room"). That is why Widar3.0 used six receivers
and a body-coordinate velocity profile.

These are simulation numbers and must never be quoted as Widar3.0 results.

To finish: download one Widar3.0 date folder (raw CSI + DFS), rerun
`python -m experiments.block_f_doppler` -- Step 1.31 reports the similarity between our
DFS and theirs.
