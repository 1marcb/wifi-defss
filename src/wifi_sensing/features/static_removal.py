"""Step 1.21 -- three ways to remove the static path (Section 9.3).

H(f, t) = H_s(f) + dynamic(t). The static part is 20-30 dB stronger and carries
no motion information.
"""

from __future__ import annotations

import numpy as np

from .filters import highpass


def mean_subtract(x: np.ndarray) -> np.ndarray:
    """9.3.1 -- subtract the time average per subcarrier. Fails when the static part drifts."""
    return x - x.mean(axis=0, keepdims=True)


def pca_remove_static(amp: np.ndarray, n_drop: int = 1, n_keep: int | None = None, return_sv: bool = False):
    """9.3.2, Listing 9.3 (CARM): SVD with subcarriers as variables, drop leading components.

    The static path is perfectly correlated across subcarriers and lands in the
    first component; motion has subcarrier-dependent phase and spreads further down.
    Check the singular values before choosing n_drop (do not over-subtract).
    """
    X = amp - amp.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    S_mod = S.copy()
    S_mod[:n_drop] = 0.0
    if n_keep is not None:
        S_mod[n_keep:] = 0.0
    out = (U * S_mod) @ Vt
    return (out, S) if return_sv else out


def highpass_remove_static(x: np.ndarray, fs: float, cutoff: float = 0.1, order: int = 4) -> np.ndarray:
    """9.3.3 -- motion lives above ~0.1 Hz, so a high-pass removes DC by construction."""
    return highpass(x, fs, cutoff, order)
