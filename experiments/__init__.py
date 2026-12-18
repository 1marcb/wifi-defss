"""Phase 1 experiments: one module per block, one function per step.

Run a whole block from the repo root:      python -m experiments.block_a_ofdm
Run everything (regenerates results/):     python -m experiments.run_all

Each step function returns (figure, metrics_dict) or just metrics; the
notebooks in notebooks/ call these same functions and display the figures.
"""
