"""Steps 1.40-1.41 -- the coherent-source problem and spatial smoothing (Sections 12.4-12.5).

Indoor "sources" are reflections of the SAME packet: s_2 = alpha s_1. Then R_s has
rank 1, the signal subspace collapses, and MUSIC fails.

Spatial smoothing (Shan, Wax, Kailath): average the covariances of P overlapping
subarrays of size m = M - P + 1. Each subarray sees the sources with a different
reference phase D^{p-1}, and the average of those rotated copies has rank min(P, L):

    R_bar = (1/P) sum_p R_p                                   (12.9)

Cost: effective aperture shrinks to m elements. Forward-only needs M >= 2L;
forward-backward (average with J R* J) relaxes this to about M >= 3L/2.
"""

from __future__ import annotations

import numpy as np


def spatial_smooth(R: np.ndarray, n_sub: int, forward_backward: bool = True) -> np.ndarray:
    """Textbook Listing 12.1. R: (M, M). n_sub = subarray size m; P = M - m + 1 subarrays."""
    M = R.shape[0]
    P = M - n_sub + 1
    if P < 1:
        raise ValueError("subarray larger than array")
    Rs = np.zeros((n_sub, n_sub), dtype=complex)
    for p in range(P):
        Rs += R[p:p + n_sub, p:p + n_sub]
    Rs /= P
    if forward_backward:
        Rs = forward_backward_average(Rs)
    return Rs


def forward_backward_average(R: np.ndarray) -> np.ndarray:
    """R_fb = (R + J R^* J) / 2, J the exchange matrix (exploits ULA conjugate symmetry)."""
    J = np.fliplr(np.eye(R.shape[0]))
    return 0.5 * (R + J @ R.conj() @ J)
