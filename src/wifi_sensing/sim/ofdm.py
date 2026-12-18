"""Steps 1.2 and 1.4 -- OFDM transmitter/receiver and least-squares channel estimation.

Transmitter:  x = IFFT(X), prepend the last N_cp samples          (6.4), (6.5)
Receiver:     drop N_cp samples, FFT -> Y[k] = H[k] X[k] + W[k]    (6.8)
CSI:          H_hat[k] = Y[k] / X[k]                               (6.9)

Arrays are in NumPy FFT order (see constants.py for the convention).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import multipath_channel
from .modulation import bpsk_preamble, qam16


def ofdm_tx(X: np.ndarray, n_cp: int) -> np.ndarray:
    """IFFT each OFDM symbol and prepend a cyclic prefix.

    X: (N,) one symbol, or (n_sym, N) a burst. Returns the serial stream.
    """
    X = np.atleast_2d(X)
    x = np.fft.ifft(X, axis=1)
    if n_cp > 0:
        x = np.concatenate([x[:, -n_cp:], x], axis=1)
    return x.reshape(-1)


def ofdm_rx(y: np.ndarray, n_cp: int, N: int, n_sym: int = 1) -> np.ndarray:
    """Strip the cyclic prefix and FFT. Returns (N,) if n_sym == 1 else (n_sym, N)."""
    L = N + n_cp
    blocks = y[: n_sym * L].reshape(n_sym, L)[:, n_cp:]
    Y = np.fft.fft(blocks, n=N, axis=1)
    return Y[0] if n_sym == 1 else Y


def ls_channel_estimate(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """H_hat = Y / X on bins where X != 0. Null bins return NaN, never inf.

    This is how the pipeline "handles the gaps without producing infinities"
    (Section 6.8, experiment 4): a NaN is visibly missing, an inf poisons
    every mean and covariance downstream.
    """
    X = np.asarray(X)
    H = np.full(np.broadcast(Y, X).shape, np.nan + 1j * np.nan, dtype=complex)
    used = np.broadcast_to(np.abs(X) > 0, H.shape)
    H[used] = (np.broadcast_to(Y, H.shape)[used]) / (np.broadcast_to(X, H.shape)[used])
    return H


@dataclass
class LinkResult:
    """Everything one simulated packet produces (used by the Block A experiments)."""

    H_hat: np.ndarray        # (N,) LS estimate from the preamble
    H_true: np.ndarray       # (N,) FFT of the channel taps
    data_tx: np.ndarray      # (n_data, N) transmitted data symbols
    data_eq: np.ndarray      # (n_data, N) received data after zero-forcing equalisation
    noise_var_bin: float     # per-bin noise variance in Y[k] (for the noise floor)
    active: np.ndarray       # (N,) bool mask of bins that carry energy


def ofdm_link(
    taps: dict[int, complex],
    snr_db: float,
    rng: np.random.Generator,
    N: int = 64,
    n_cp: int = 16,
    n_data: int = 20,
    active: np.ndarray | None = None,
) -> LinkResult:
    """One packet: BPSK preamble symbol + n_data 16-QAM symbols through a multipath channel.

    `active` is a boolean mask over FFT bins; inactive bins (DC, guards) carry zero.
    The channel is estimated from the preamble and used to equalise the data symbols.
    """
    active = np.ones(N, dtype=bool) if active is None else np.asarray(active, dtype=bool)

    pre = np.zeros(N, dtype=complex)
    pre[active] = bpsk_preamble(int(active.sum()), rng)
    data = np.zeros((n_data, N), dtype=complex)
    data[:, active] = qam16(n_data * int(active.sum()), rng).reshape(n_data, -1)

    burst = np.vstack([pre, data])
    x = ofdm_tx(burst, n_cp)
    y, h = multipath_channel(x, taps, snr_db, rng)

    # Recover the per-bin noise variance that multipath_channel used:
    # time-domain var = P_y / SNR; an unnormalised N-point FFT multiplies it by N.
    p_y = np.mean(np.abs(np.convolve(x, h)[: len(x)]) ** 2)
    noise_var_bin = N * p_y / 10 ** (snr_db / 10)

    Y = ofdm_rx(y, n_cp, N, n_sym=1 + n_data)
    H_hat = ls_channel_estimate(Y[0], pre)
    H_true = np.fft.fft(h, N)
    with np.errstate(invalid="ignore", divide="ignore"):
        data_eq = np.where(active, Y[1:] / H_hat, 0)
    return LinkResult(H_hat, H_true, data, data_eq, noise_var_bin, active)
