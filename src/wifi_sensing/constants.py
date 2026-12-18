"""Physical constants and 802.11 OFDM numerology (textbook Section 2.2, Table 2.1).

FFT-ordering convention (failure mode in Section 6.10 -- write it down and keep it):
    We index subcarriers with SIGNED integers k = -N/2 .. N/2-1, where k = 0 is DC.
    NumPy's FFT stores bin k at array position k % N (negative k in the upper half).
    Use `fft_bins(k, N)` to go from signed index to array position.
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0                 # speed of light, m/s
SUBCARRIER_SPACING = 312.5e3      # Hz, 802.11a/g/n/ac (Table 2.1)

FC_2G4 = 2.437e9                  # channel 6
FC_5G = 5.8e9                     # the book's default 5 GHz carrier


def wavelength(fc: float) -> float:
    """lambda = c / f_c  (5.8 GHz -> 5.17 cm, 2.4 GHz -> 12.3 cm)."""
    return C / fc


# --- 802.11 PHY numerology (Table 2.1) ------------------------------------
# Active ("used") tones = data + pilots. Everything else in the FFT is a null.
PHY = {
    #  name          BW(MHz) N_FFT  used  highest |k|  DC nulls (|k| <= dc_half)
    "legacy20": dict(bw=20e6, n_fft=64, used=52, k_max=26, dc_half=0),
    "ht20": dict(bw=20e6, n_fft=64, used=56, k_max=28, dc_half=0),
    "ht40": dict(bw=40e6, n_fft=128, used=114, k_max=58, dc_half=1),
    "vht80": dict(bw=80e6, n_fft=256, used=242, k_max=122, dc_half=1),
}


def active_subcarriers(phy: str = "ht20") -> np.ndarray:
    """Signed indices of the active (data + pilot) tones for a PHY.

    ht20  -> -28..-1, 1..28   (56 tones)
    ht40  -> -58..-2, 2..58   (114 tones)
    """
    p = PHY[phy]
    k = np.arange(-p["k_max"], p["k_max"] + 1)
    k = k[np.abs(k) > p["dc_half"]]
    assert k.size == p["used"], f"{phy}: expected {p['used']} tones, got {k.size}"
    return k


def fft_bins(k: np.ndarray, n_fft: int) -> np.ndarray:
    """Signed subcarrier index -> NumPy FFT array position."""
    return np.asarray(k) % n_fft


def active_mask(phy: str = "ht20") -> np.ndarray:
    """Boolean mask over the N_FFT bins (NumPy order) that are active."""
    n_fft = PHY[phy]["n_fft"]
    mask = np.zeros(n_fft, dtype=bool)
    mask[fft_bins(active_subcarriers(phy), n_fft)] = True
    return mask


# --- Intel 5300 subcarrier grouping (Section 6.5) --------------------------
# The card reports 30 groups, not every tone. These are the signed indices it
# reports (Linux 802.11n CSI Tool documentation).
INTEL5300_SUBCARRIERS_20MHZ = np.array(
    list(range(-28, -1, 2)) + [-1, 1] + list(range(3, 28, 2)) + [28]
)
INTEL5300_SUBCARRIERS_40MHZ = np.array(list(range(-58, -1, 4)) + list(range(2, 59, 4)))

assert INTEL5300_SUBCARRIERS_20MHZ.size == 30
assert INTEL5300_SUBCARRIERS_40MHZ.size == 30
