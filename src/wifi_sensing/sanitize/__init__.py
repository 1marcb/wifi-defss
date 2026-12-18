"""Phase sanitization (Chapter 8, Block C). Three methods, one rule:

    linear      works on one antenna; destroys time of flight     (Method 1)
    conjugate   needs >= 2 antennas on ONE card; keeps AoA        (Method 2)
    ratio       needs >= 2 antennas on ONE card; most sensitive   (Method 3)
"""

from .conjugate import sanitize_conj, sanitize_conj_unbalanced
from .linear import sanitize_linear, sanitize_linear_listing_8_1, sanitize_linear_lstsq, sanitize_linear_multi
from .metrics import arc_angle, fit_circle, mobius_amplification, phase_rmse
from .ratio import sanitize_ratio

__all__ = [
    "sanitize_conj", "sanitize_conj_unbalanced",
    "sanitize_linear", "sanitize_linear_listing_8_1", "sanitize_linear_lstsq", "sanitize_linear_multi",
    "arc_angle", "fit_circle", "mobius_amplification", "phase_rmse",
    "sanitize_ratio",
]
