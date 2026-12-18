# Checkpoint F -- Doppler and activity recognition

**Status: passed (simulation + real Widar3.0, 2026-12-18).**
Notebook: `notebooks/checkpoint_F_doppler.ipynb`

## Real data: Widar3.0 20181128 (user 6, room 2, 6 gestures)

748 gesture instances (6 receivers each; 2 skipped for truncated captures), our DFS per
receiver -> 22 handcrafted features x 6 receivers:

| Split | SVM | Random forest |
|---|---|---|
| Random over recordings (in-domain) | **94.9 ± 1.7 %** | 88.4 ± 1.5 % |
| Leave-one-repetition-out (session proxy) | 95.7 ± 2.0 % | 93.4 ± 2.7 % |
| Leave-one-location-out | 69.9 ± 6.3 % | 68.2 ± 7.2 % |
| Leave-one-orientation-out | **45.2 ± 8.0 %** | 42.4 ± 8.2 % |

**The gap is the result.** In-domain the classifier is as good as the published 92.7 %;
move the person to an unseen location and it loses 25 points; turn them to an unseen
orientation and it loses 50 -- orientation is Widar3.0's weakest axis (Table 11.2), because
a gesture's Doppler is its velocity projected on each link's Fresnel normal. That is the
entanglement BVP was invented to remove (published: 82.6 % cross-orientation with BVP + a
deep network over all users -- different input, model and data, so a reference, not a target).
One date has one user and one room: leave-one-user/room-out need another date.

Step 1.31: the authors' precomputed DFS is only on their FTP, so our DFS was validated
against a line-by-line port of their `get_doppler_spectrum.m` on the same raw captures:
similarity **0.73 ± 0.12** (24 captures) vs **0.48** for a different gesture at the same
receiver. Their single-PCA-component spectrogram is speckled; ours averages 60 streams --
Step 1.30's averaging gain, visible on real data.

![real confusion](../../results/figures/block_f_doppler/step_1_34_real_widar_confusion.png)

## Simulation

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

**Resume line (Section 11.7):** "Built a CSI activity-recognition pipeline achieving 94.9 %
in-domain and 45.2 % leave-one-orientation-out on Widar3.0 (one user, 6 gestures),
characterising the domain-shift gap."
