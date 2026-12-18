"""Step 1.22 -- Butterworth band-pass design (Section 9.4, Table 9.1).

Butterworth because it is maximally flat in the passband: a Chebyshev would
ripple the amplitude of the waveform you are about to measure.
Second-order sections (output="sos") because high-order filters at very low
cutoffs are numerically unstable in transfer-function form. sosfiltfilt because
forward-backward filtering has exactly zero phase distortion.

PLOT EVERY FREQUENCY RESPONSE BEFORE USING THE FILTER.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, decimate, sosfiltfilt, sosfreqz

# Table 9.1: band-pass settings by phenomenon.
BANDS = {
    "respiration": dict(band=(0.15, 0.5), order=4),
    "heart_rate": dict(band=(0.8, 2.0), order=4),
    "gross_motion": dict(band=(0.3, 80.0), order=4),
    "fine_gesture": dict(band=(2.0, 60.0), order=4),
}


def design_bandpass(fs: float, low: float, high: float, order: int = 4):
    if not (0 < low < high < fs / 2):
        raise ValueError(f"need 0 < low < high < fs/2; got low={low}, high={high}, fs={fs}")
    return butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 4, axis: int = 0) -> np.ndarray:
    """Zero-phase Butterworth band-pass (Listing 9.4). Complex input is filtered per part."""
    sos = design_bandpass(fs, low, high, order)
    if np.iscomplexobj(x):
        return sosfiltfilt(sos, x.real, axis=axis) + 1j * sosfiltfilt(sos, x.imag, axis=axis)
    return sosfiltfilt(sos, x, axis=axis)


def highpass(x: np.ndarray, fs: float, cutoff: float, order: int = 4, axis: int = 0) -> np.ndarray:
    sos = butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    if np.iscomplexobj(x):
        return sosfiltfilt(sos, x.real, axis=axis) + 1j * sosfiltfilt(sos, x.imag, axis=axis)
    return sosfiltfilt(sos, x, axis=axis)


def frequency_response(fs: float, low: float, high: float, order: int = 4, n: int = 4096):
    """Listing 9.4 plot_response: (freqs_hz, magnitude_db)."""
    sos = design_bandpass(fs, low, high, order)
    w, h = sosfreqz(sos, worN=n, fs=fs)
    return w, 20 * np.log10(np.abs(h) + 1e-12)


def settling_time(low_hz: float, periods: float = 10.0) -> float:
    """Rule of thumb (Section 9.4): keep windows >= ten periods of the lowest passband frequency."""
    return periods / low_hz


def decimate_to(x: np.ndarray, fs_in: float, fs_out: float, axis: int = 0) -> np.ndarray:
    """Stage 4 (Section 9.5): anti-aliased integer decimation."""
    q = int(round(fs_in / fs_out))
    if q <= 1:
        return x
    return decimate(x, q, axis=axis, zero_phase=True)
