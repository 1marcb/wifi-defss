# WiFi CSI Sensing

An OFDM channel simulator and a WiFi Channel State Information (CSI) processing pipeline,
built from first principles in Python: phase sanitization, Doppler spectrograms, activity
recognition with honest cross-domain evaluation, MUSIC and SpotFi angle/delay estimation.

Follows *WiFi Channel State Information Sensing -- Theory, Implementation, and a Staged
Project* (kept locally as `docs/WiFi-CSI-Sensing-Textbook.pdf`, not redistributed here). This
repository is **Phase 1: simulation only, $0 of hardware** -- 47 steps across eight blocks (A-H).

## Quick start

```powershell
# one-time (already done on this laptop) -- see docs/setup.md
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1

& $env:USERPROFILE\venvs\wifi-env\Scripts\Activate.ps1
pytest                              # 69 tests against ground truth (~5 s)
python -m experiments.run_all       # regenerate every figure and table (~2 min)
```

Then open `notebooks/checkpoint_A_ofdm.ipynb` (kernel "Python (wifi-env)") and work forward.

## See it work

Run from the repository root with the environment active. Each block prints its numbers and
writes figures to `results/figures/<block>/` and a table to `results/tables/<block>.md`.

| Command | What you see | Time |
|---|---|---|
| `python -m experiments.block_a_ofdm` | OFDM link, CSI = Y/X at the noise floor, cyclic-prefix demo | ~5 s |
| `python -m experiments.block_b_geometry` | Fresnel fringes, sensitivity map, breathing and blind spots | ~10 s |
| `python -m experiments.block_c_sanitize` | phase-sanitization benchmark vs SNR, Moebius arc | ~5 s |
| `python -m experiments.block_d_conditioning` | resample, Hampel, static removal, band-pass (four-panel) | ~5 s |
| `python -m experiments.block_e_real_data` | real CSI: SignFi vs Widar3.0, coherence check *(needs data)* | ~10 s |
| `python -m experiments.block_f_doppler` | Doppler spectrograms, five-split classification (sim + real) | ~1-3 min |
| `python -m experiments.block_g_music` | MUSIC: resolution, coherent sources, real arrays | ~10 s |
| `python -m experiments.block_h_spotfi` | SpotFi 2D angle-delay heatmaps | ~40 s |
| `python -m experiments.run_all` | all of the above + `results/PHASE1_RESULTS.md` | ~2 min |

Blocks A-D and the simulated parts of F-H need no data. To play with the simulator directly:

```python
import numpy as np
from wifi_sensing.sim import ofdm_link
r = ofdm_link({0: 1.0, 3: 0.5j, 7: 0.25}, snr_db=20, rng=np.random.default_rng(0))
print(np.abs(r.H_hat[:5] - r.H_true[:5]))      # CSI error per subcarrier
```

## Phase 1 status

| Block | Chapter | Steps | Checkpoint |
|---|---|---|---|
| A -- OFDM and the origin of CSI | 6 | 1.1-1.6 | ✅ passed |
| B -- Geometry and Fresnel zones | 7 | 1.7-1.12 | ✅ passed |
| C -- Impairments and phase sanitization | 8 | 1.13-1.18 | ✅ passed |
| D -- Conditioning and filtering | 9 | 1.19-1.23 | ✅ passed |
| E -- Real data (SignFi, Widar3.0) | 10 | 1.24-1.27 | ✅ passed |
| F -- Doppler and classification | 11 | 1.28-1.34 | ✅ passed (simulation + real Widar3.0) |
| G -- MUSIC | 12 | 1.35-1.42 | ✅ passed (synthetic + real Intel 5300 CSI) |
| H -- SpotFi | 13 | 1.43-1.47 | ✅ passed (synthetic + real Intel 5300 CSI) |

Step-by-step detail: [`docs/phase1_tracker.md`](docs/phase1_tracker.md). All numbers:
[`results/PHASE1_RESULTS.md`](results/PHASE1_RESULTS.md). Checkpoint write-ups:
[`docs/checkpoints/`](docs/checkpoints/). Datasets and how they were obtained:
[`docs/datasets.md`](docs/datasets.md).

## Highlights

- **LS channel estimate sits on the noise floor** (error variance 1.15x the predicted
  N sigma^2/|X|^2); removing the cyclic prefix drops EVM from -29 to -11 dB.
- **Fresnel ellipses emerge undrawn** from a 2 mm-resolution sensitivity map; blind spots
  repeat every 0.973 zones (theory 1).
- **Sanitization benchmark vs ground truth** (RMS phase error vs SNR, three methods) --
  including a bug in the textbook's Listing 8.1 (uncentred indices) and a quantitative
  account of why linear detrending fails first.
- **Doppler pipeline** tracks true Doppler within 0.37 Hz with the correct sign;
  subcarrier averaging gain measured as K^0.51 (theory sqrt K).
- **Honest evaluation on real Widar3.0 data:** 94.9 % in-domain, 69.9 % leave-one-location-out,
  45.2 % leave-one-orientation-out (SVM, 748 gestures) -- the domain-shift gap, measured.
- **MUSIC** resolves sources 4 deg apart where the 3-element beamformer needs ~50 deg;
  coherent multipath breaks it and forward-backward smoothing repairs it.
- **SpotFi** 2D MUSIC with the corrected 30 x 32 smoothed matrix; shows that the standard
  (15 x 2) window cannot separate two paths at the same delay, and how to fix it in simulation.
- **Real data:** a NumPy-2-safe Intel 5300 parser; MUSIC and SpotFi agree on real Widar3.0
  receivers; SignFi's stored CSI fails a physical coherence check (documented in `docs/datasets.md`).

## Repository layout

```
src/wifi_sensing/          the library (pip install -e . makes it importable everywhere)
    sim/                   OFDM, multipath channel, geometry, impairments, array + activity simulators
    sanitize/              linear detrending, conjugate multiplication, CSI ratio, metrics
    features/              resampling, Hampel, static removal, filters, STFT, Doppler, features
    array/                 steering vectors, MUSIC, MDL/AIC, spatial smoothing, SpotFi
    models/                classifiers and the five evaluation splits
    io/                    dataset/capture readers -- the ONLY hardware-aware code
experiments/               one script per block, one function per step -> results/
notebooks/                 one checkpoint notebook per block (A-H)
tests/                     pytest: every step asserted against ground truth
results/                   generated figures/ and tables/ (+ PHASE1_RESULTS.md)
docs/                      setup, datasets, step tracker, checkpoint notes, textbook
matlab/                    optional toolbox cross-checks (Appendix B)
firmware/                  ESP32 C code (Phase 4, empty for now)
scripts/setup_env.ps1      one-shot laptop setup
```

**One rule:** outside `io/`, CSI is always a complex array of shape `(T, K, M)` =
(packets, subcarriers, antennas) with timestamps `(T,)` in seconds. Nothing else knows
which card or dataset produced it -- that is what lets this code run unchanged on the
Raspberry Pi in Phase 3.

## Responsible use

Sense only your own network and devices, with explicit consent from anyone in the data
(textbook Appendix D). Public datasets are used under their authors' terms and are never
committed to this repository.
