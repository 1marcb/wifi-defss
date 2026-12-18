## Block F -- Doppler and activity recognition

### Doppler (simulation)

| Check | Result |
|---|---|
| Our STFT vs scipy.signal.stft, max abs difference | 0.0e+00 |
| Walk DFS ridge vs ground-truth Doppler: median / 90th pct error | 0.37 / 0.73 Hz (bin 1.56 Hz) |
| Doppler sign agreement (CSI ratio keeps the sign) | 100 % |
| Averaging gain: log-log slope of detection SNR vs K | 0.51 (theory 0.50) |
| Step 1.31 Widar3.0 DFS validation (real data) | ours vs the authors' algorithm on the same recording: similarity 0.73 ± 0.12 over 24 recordings (different gesture, same receiver: 0.48) |

### Activity recognition -- REAL Widar3.0 (20181128: user 6, room 2, 6 gestures x 5 locations x 5 orientations x 5 repetitions)

Our DFS per receiver -> 22 features x 6 receivers. One date has one user and one room, so
leave-one-user/room-out are not possible here; repetition stands in for session. Published Widar3.0
(BVP + deep network, all users): 92.7 % in-domain, 89.7 % cross-location, 82.6 % cross-orientation --
different input, model and data, so a reference, not a target.

748 gesture instances used; 2 skipped (user6-5-3-3-2: truncated ['user6-5-3-3-2-r4.dat']; user6-6-2-5-2: truncated ['user6-6-2-5-2-r5.dat']).

**SVM (RBF)**

| Split | Accuracy | Macro F1 | Worst class (recall) | Folds |
|---|---|---|---|---|
| Random over recordings (in-domain) | 94.9 ± 1.7 % | 0.948 ± 0.017 | Push&Pull (93 %) | 5 |
| Leave-one-repetition-out (session proxy) | 95.7 ± 2.0 % | 0.957 ± 0.020 | Push&Pull (92 %) | 5 |
| Leave-one-location-out | 69.9 ± 6.3 % | 0.693 ± 0.065 | Draw-O(H) (65 %) | 5 |
| Leave-one-orientation-out | 45.2 ± 8.0 % | 0.427 ± 0.092 | Draw-O(H) (22 %) | 5 |

**Random forest**

| Split | Accuracy | Macro F1 | Worst class (recall) | Folds |
|---|---|---|---|---|
| Random over recordings (in-domain) | 88.4 ± 1.5 % | 0.883 ± 0.016 | Draw-O(H) (81 %) | 5 |
| Leave-one-repetition-out (session proxy) | 93.4 ± 2.7 % | 0.935 ± 0.026 | Draw-Zigzag(H) (91 %) | 5 |
| Leave-one-location-out | 68.2 ± 7.2 % | 0.676 ± 0.076 | Draw-O(H) (50 %) | 5 |
| Leave-one-orientation-out | 42.4 ± 8.2 % | 0.391 ± 0.095 | Draw-O(H) (18 %) | 5 |

**Majority class**

| Split | Accuracy | Macro F1 | Worst class (recall) | Folds |
|---|---|---|---|---|
| Random over recordings (in-domain) | 12.2 ± 1.1 % | 0.036 ± 0.003 | Push&Pull (0 %) | 5 |
| Leave-one-repetition-out (session proxy) | 16.7 ± 0.1 % | 0.048 ± 0.000 | Sweep (0 %) | 5 |
| Leave-one-location-out | 16.7 ± 0.1 % | 0.048 ± 0.000 | Sweep (0 %) | 5 |
| Leave-one-orientation-out | 16.7 ± 0.1 % | 0.048 ± 0.000 | Sweep (0 %) | 5 |

### Activity recognition -- SIMULATED dataset, not Widar3.0

432 recordings (6 classes incl. empty room; 3 users x 3 rooms x
4 orientations x 2 sessions), 1728 windows of 2 s (1 s hop), 22
handcrafted DFS features. Folds are mean +/- std.

**SVM (RBF)**

| Split | Accuracy | Macro F1 | Worst class (recall) | Folds |
|---|---|---|---|---|
| Random over frames (leaky) | 86.4 ± 2.5 % | 0.863 ± 0.026 | sweep (72 %) | 5 |
| Leave-one-session-out | 82.6 ± 2.4 % | 0.823 ± 0.023 | sweep (62 %) | 5 |
| Leave-one-user-out | 70.6 ± 3.9 % | 0.685 ± 0.049 | circle (39 %) | 3 |
| Leave-one-room-out | 74.9 ± 4.7 % | 0.743 ± 0.041 | sweep (48 %) | 3 |
| Leave-one-orientation-out | 74.7 ± 12.3 % | 0.711 ± 0.155 | sweep (45 %) | 4 |

**Random forest**

| Split | Accuracy | Macro F1 | Worst class (recall) | Folds |
|---|---|---|---|---|
| Random over frames (leaky) | 89.3 ± 1.3 % | 0.893 ± 0.013 | sweep (78 %) | 5 |
| Leave-one-session-out | 81.4 ± 3.4 % | 0.811 ± 0.034 | sweep (62 %) | 5 |
| Leave-one-user-out | 65.4 ± 6.1 % | 0.630 ± 0.075 | circle (17 %) | 3 |
| Leave-one-room-out | 73.0 ± 5.0 % | 0.722 ± 0.047 | sweep (39 %) | 3 |
| Leave-one-orientation-out | 70.2 ± 13.0 % | 0.664 ± 0.164 | sweep (36 %) | 4 |

**Majority class**

| Split | Accuracy | Macro F1 | Worst class (recall) | Folds |
|---|---|---|---|---|
| Random over frames (leaky) | 14.4 ± 0.5 % | 0.042 ± 0.001 | walk (0 %) | 5 |
| Leave-one-session-out | 16.7 ± 0.0 % | 0.048 ± 0.000 | walk (0 %) | 5 |
| Leave-one-user-out | 16.7 ± 0.0 % | 0.048 ± 0.000 | walk (0 %) | 3 |
| Leave-one-room-out | 16.7 ± 0.0 % | 0.048 ± 0.000 | walk (0 %) | 3 |
| Leave-one-orientation-out | 16.7 ± 0.0 % | 0.048 ± 0.000 | walk (0 %) | 4 |

**The gap is the result:** SVM 86.4 % on the leaky random-frame split vs
70.6 % on leave-one-user-out.
