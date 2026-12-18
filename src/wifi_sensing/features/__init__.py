"""Signal conditioning and feature extraction (Chapters 9 and 11, Blocks D and F).

resample           Step 1.19  uniform resampling from irregular timestamps
hampel             Step 1.20  Hampel outlier filter
static_removal     Step 1.21  mean subtraction, PCA, high-pass
filters            Step 1.22  Butterworth band-pass (Table 9.1), decimation
conditioning       Step 1.23  the full chain as one function
stft               Step 1.28  STFT written out
doppler            Steps 1.29-1.31  DFS profiles, sqrt(K) averaging gain, DFS comparison
activity_features  Step 1.32  torso frequency, bandwidth, energy, asymmetry, duration
"""

from .activity_features import FEATURE_NAMES, extract_features, window_frames
from .conditioning import ConditioningStages, coherence_check, condition, select_subcarriers
from .doppler import (deflection_snr, dfs_pipeline, dfs_profile, dfs_similarity, doppler_from_path, ridge_frequency,
                      widar_reference_dfs)
from .filters import BANDS, bandpass, decimate_to, design_bandpass, frequency_response, highpass, settling_time
from .hampel import hampel, hampel_complex
from .resample import interpacket_intervals, resample_uniform
from .static_removal import highpass_remove_static, mean_subtract, pca_remove_static
from .stft import STFT_PRESETS, spectrogram, stft

__all__ = [
    "FEATURE_NAMES", "extract_features", "window_frames",
    "ConditioningStages", "coherence_check", "condition", "select_subcarriers",
    "deflection_snr", "dfs_pipeline", "dfs_profile", "dfs_similarity", "doppler_from_path", "ridge_frequency",
    "widar_reference_dfs",
    "BANDS", "bandpass", "decimate_to", "design_bandpass", "frequency_response", "highpass", "settling_time",
    "hampel", "hampel_complex", "interpacket_intervals", "resample_uniform",
    "highpass_remove_static", "mean_subtract", "pca_remove_static",
    "STFT_PRESETS", "spectrogram", "stft",
]
