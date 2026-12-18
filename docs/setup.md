# Setting up a laptop for this project

Phase 1 needs no hardware: a laptop and Python (textbook Section 5.1).

## What is installed where

| Thing | Location | Why there |
|---|---|---|
| Code, docs, results | this folder (inside OneDrive) | small, worth syncing/backing up |
| Python virtual env `wifi-env` | `%USERPROFILE%\venvs\wifi-env` | ~20k files; OneDrive would sync them forever |
| Datasets / captures | `%USERPROFILE%\wifi-csi-data` (override with env var `WIFI_CSI_DATA`) | gigabytes; never in OneDrive or git |
| Jupyter kernel | "Python (wifi-env)" | so notebooks use the right environment |

Python 3.13, NumPy, SciPy, Matplotlib, scikit-learn, h5py, CSIKit, Jupyter and pytest
are installed. Exact versions: `requirements-lock.txt`.
Not installed yet, on purpose: `torch` (Phase 6: `pip install -e .[ml]`) and
`pyserial` (Phase 4: `pip install -e .[hw]`).

## One-time setup (already done on this laptop)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
```

Re-running it is safe: it reuses the environment and only installs what is missing.

## Daily use

```powershell
# activate (VS Code does this automatically in new terminals)
& $env:USERPROFILE\venvs\wifi-env\Scripts\Activate.ps1

pytest                                   # 64 tests, ~5 s -- keep them green
python -m experiments.block_c_sanitize   # regenerate one block's figures/tables
python -m experiments.run_all            # regenerate everything (~5 min)
jupyter lab notebooks                    # or open the .ipynb files in VS Code
```

In VS Code: open this folder, accept the recommended Python and Jupyter extensions,
and select the interpreter `wifi-env` if it is not picked automatically
(`.vscode/settings.json` points at it). The Testing panel runs `tests/`.

## Git

The folder is a git repository with no commits yet. Before the first commit, set your
identity once:

```powershell
git config --global user.name  "Your Name"
git config --global user.email "you@example.com"
git add -A
git commit -m "Phase 1: simulation pipeline, Blocks A-H"
```

The textbook recommends committing after every step with the step number in the
message (Section 5.5). `.gitignore` already keeps datasets (`*.mat`, `*.dat`,
`*.pcap`), the textbook PDF and Python caches out of the repository.

## If something breaks

- `Activate.ps1 cannot be loaded`: run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once (this laptop already has it).
- `ModuleNotFoundError: wifi_sensing`: the environment is not active, or the editable
  install is missing -- rerun `scripts\setup_env.ps1`.
- Notebook cannot import `experiments`: open it from the `notebooks/` folder (the first
  cell adds the repo root to the path).
- `loadmat` raises `NotImplementedError`: the file is MATLAB v7.3 (HDF5). Use
  `wifi_sensing.io.load_variables`, which handles both formats.
