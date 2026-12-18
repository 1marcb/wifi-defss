"""Array processing (Chapters 12-13, Blocks G and H).

steering   Step 1.35   steering vector, beam pattern, half-power beamwidth
music      Steps 1.37-1.39  covariance, MUSIC, Bartlett baseline, MDL/AIC, resolution test
smoothing  Steps 1.40-1.41  spatial and forward-backward smoothing
spotfi     Steps 1.43-1.47  joint steering vector, 30x32 smoothed matrix, 2D MUSIC, clustering
"""

from .music import (aic_order, bartlett_spectrum, find_doa_peaks, mdl_order, music_spectrum, noise_subspace,
                    resolved, sample_covariance)
from .smoothing import forward_backward_average, spatial_smooth
from .spotfi import (cluster_peaks, direct_path_likelihood, find_peaks_2d, joint_steering_vector, spotfi_music,
                     spotfi_smoothed_matrix)
from .steering import array_factor, half_power_beamwidth_deg, steering_matrix, steering_vector

__all__ = [
    "aic_order", "bartlett_spectrum", "find_doa_peaks", "mdl_order", "music_spectrum", "noise_subspace",
    "resolved", "sample_covariance", "forward_backward_average", "spatial_smooth",
    "cluster_peaks", "direct_path_likelihood", "find_peaks_2d", "joint_steering_vector", "spotfi_music",
    "spotfi_smoothed_matrix", "array_factor", "half_power_beamwidth_deg", "steering_matrix", "steering_vector",
]
