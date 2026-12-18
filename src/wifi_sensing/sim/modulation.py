"""Step 1.1 -- 16-QAM symbol mapping (Gray coded, unit average power)."""

from __future__ import annotations

import numpy as np

# Gray code per axis, as in 802.11: bits (b0 b1) -> level
#   00 -> -3,  01 -> -1,  11 -> +1,  10 -> +3
_GRAY_LEVEL = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
_LEVEL_GRAY = {v: k for k, v in _GRAY_LEVEL.items()}
QAM16_NORM = np.sqrt(10.0)  # E|X|^2 = (2*(1+9)/4)*2 / 10 = 1


def qam16_map(bits: np.ndarray) -> np.ndarray:
    """Map a bit array (length multiple of 4) to unit-power 16-QAM symbols.

    Bits [b0 b1 b2 b3] -> I from (b0 b1), Q from (b2 b3).
    """
    bits = np.asarray(bits, dtype=int).reshape(-1, 4)
    i = np.array([_GRAY_LEVEL[(a, b)] for a, b in bits[:, :2]])
    q = np.array([_GRAY_LEVEL[(a, b)] for a, b in bits[:, 2:]])
    return (i + 1j * q) / QAM16_NORM


def qam16_demap(symbols: np.ndarray) -> np.ndarray:
    """Hard-decision demapper: nearest constellation point -> bits."""
    s = np.asarray(symbols) * QAM16_NORM
    levels = np.array([-3, -1, 1, 3])

    def nearest(x):
        return levels[np.argmin(np.abs(x[:, None] - levels[None, :]), axis=1)]

    i, q = nearest(s.real), nearest(s.imag)
    out = [(*_LEVEL_GRAY[a], *_LEVEL_GRAY[b]) for a, b in zip(i, q)]
    return np.array(out, dtype=int).reshape(-1)


def qam16(nsym: int, rng: np.random.Generator) -> np.ndarray:
    """Random unit-power 16-QAM symbols (textbook Listing 6.1)."""
    bits = rng.integers(0, 2, size=4 * nsym)
    return qam16_map(bits)


def constellation() -> np.ndarray:
    """All 16 ideal points (unit average power)."""
    lv = np.array([-3, -1, 1, 3])
    return (lv[:, None] + 1j * lv[None, :]).reshape(-1) / QAM16_NORM


def bpsk_preamble(n: int, rng: np.random.Generator) -> np.ndarray:
    """Constant-modulus +/-1 training sequence (L-LTF / HT-LTF are BPSK)."""
    return rng.choice([-1.0, 1.0], size=n).astype(complex)


def evm_db(received: np.ndarray, reference: np.ndarray) -> float:
    """Error-vector magnitude in dB relative to reference power."""
    err = np.mean(np.abs(received - reference) ** 2)
    return float(10 * np.log10(err / np.mean(np.abs(reference) ** 2)))
