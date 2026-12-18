"""Step 1.28 -- the short-time Fourier transform, written out (Section 11.2).

    X(m, w) = sum_n x[n] w[n - mR] exp(-j w n)            (11.3)

Frequency resolution df = fs / N_window; time resolution = window duration.
Their product is fixed -- you cannot improve both. Table 11.1 gives presets.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window

# Table 11.1: STFT parameters by target phenomenon (window seconds, overlap fraction).
STFT_PRESETS = {
    "respiration": dict(window_s=30.0, overlap=0.9),
    "gesture": dict(window_s=0.64, overlap=0.875),
    "gross_activity": dict(window_s=1.5, overlap=0.6),
}


def stft(x: np.ndarray, fs: float, nperseg: int = 256, noverlap: int | None = None, window: str = "hann",
         two_sided: bool = True):
    """STFT along axis 0, vectorised over trailing axes.

    x: (T, ...) real or complex. Returns (freqs (F,), times (n_frames,), Z (F, n_frames, ...)).
    Two-sided output is in fftshift order (negative frequencies first) -- Doppler has a sign.
    Scaling matches scipy.signal.stft: Z = FFT(window * frame) / sum(window).
    """
    x = np.asarray(x)
    noverlap = nperseg // 2 if noverlap is None else noverlap
    hop = nperseg - noverlap
    if hop <= 0:
        raise ValueError("noverlap must be smaller than nperseg")
    if x.shape[0] < nperseg:
        raise ValueError(f"signal length {x.shape[0]} shorter than window {nperseg}")
    n_frames = 1 + (x.shape[0] - nperseg) // hop
    w = get_window(window, nperseg)
    idx = np.arange(nperseg)[None, :] + hop * np.arange(n_frames)[:, None]       # (n_frames, nperseg)
    frames = x[idx]                                                                # (n_frames, nperseg, ...)
    frames = frames * w.reshape((1, nperseg) + (1,) * (x.ndim - 1))
    Z = np.fft.fft(frames, axis=1) / w.sum()                                       # (n_frames, nperseg, ...)
    Z = np.moveaxis(Z, 1, 0)                                                       # (F, n_frames, ...)
    freqs = np.fft.fftfreq(nperseg, 1 / fs)
    times = (np.arange(n_frames) * hop + nperseg / 2) / fs
    if two_sided:
        return np.fft.fftshift(freqs), times, np.fft.fftshift(Z, axes=0)
    half = nperseg // 2 + 1
    return np.abs(freqs[:half]), times, Z[:half]


def spectrogram(x, fs, window_s: float, overlap: float = 0.75, window: str = "hann"):
    """Power spectrogram |X(m, w)|^2 with the window given in seconds."""
    nperseg = max(8, int(round(window_s * fs)))
    f, t, Z = stft(x, fs, nperseg, int(overlap * nperseg), window)
    return f, t, np.abs(Z) ** 2
