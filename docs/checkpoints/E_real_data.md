# Checkpoint E -- real data

**Status: PENDING -- dataset not yet downloaded.** This checkpoint opens the hardware phases.
Notebook: `notebooks/checkpoint_E_real_data.ipynb`

What is ready:
- `io/signfi.py` loads SignFi into the project's (instances, T, K, M) layout, finding axes
  by size and reading both MATLAB v7 and v7.3 (HDF5) files -- tested on synthetic files
  in both formats.
- `io/csi_reader.py` wraps CSIKit for raw captures (Intel 5300 .dat, Nexmon, ESP32, ...),
  undoes the Intel 32-bit microsecond timestamp wrap, and drops odd-shaped frames.
- `experiments/block_e_real_data.py` runs Steps 1.24, 1.25 and 1.27 unchanged on SignFi,
  and Step 1.26 on Widar3.0 `.dat` files (SignFi has no per-packet timestamps).

To close it:
1. Accept SignFi's Terms of Use and download `dataset_lab_276_dl.mat` (1.44 GB) into
   `%USERPROFILE%\wifi-csi-data\signfi\` -- see `docs/datasets.md`.
2. `python -m experiments.block_e_real_data` and look at the raw-phase plot: twenty
   packets should be twenty lines with different slopes -- Equation 8.3 in real data.
3. Fill in this note with what was uglier than the simulation.
