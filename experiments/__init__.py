"""Phase 1 experiments: one module per block, one function per step.

Run a whole block from the repo root:      python -m experiments.block_a_ofdm
Run everything (regenerates results/):     python -m experiments.run_all

Each step function returns (figure, metrics_dict) or just metrics; the
notebooks in notebooks/ call these same functions and display the figures.
"""

import os

# Cap BLAS threads BEFORE NumPy loads. OpenBLAS reserves a buffer per thread at import:
# on a 20-thread laptop numpy+scipy+sklearn commit ~1.3 GB before doing any work (284 MB
# with 4 threads), enough to cause out-of-memory errors when other apps are open.
# scripts/setup_env.ps1 also installs a .pth hook that does this for every venv process.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import matplotlib  # noqa: E402

# Scripts only save PNGs, so use the non-interactive Agg backend. The Windows default
# (TkAgg) ties figures to Tk's main-thread event loop; Block F's threaded feature
# extraction then triggers "RuntimeError: main thread is not in main loop" when
# figures are garbage-collected off the main thread. Notebooks keep their inline backend.
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
