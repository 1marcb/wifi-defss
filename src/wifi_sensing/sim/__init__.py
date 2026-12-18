"""Simulation: everything Phase 1 generates with known ground truth.

modulation   Step 1.1    16-QAM mapper, BPSK preamble, EVM
ofdm         Steps 1.2, 1.4  OFDM TX/RX, LS channel estimate (CSI), full link
channel      Step 1.3    tapped-delay-line multipath + AWGN, Equation (6.3)
geometry     Steps 1.7-1.12  path length, Fresnel zones, sensitivity map, breathing
impairments  Step 1.13   STO / PLL / CFO, packet-timing jitter, outliers
array_sim    Steps 1.15, 1.36, 1.43  multi-antenna rays, ULA snapshots, SpotFi CSI
activity     Block F     synthetic activity dataset with user/room/orientation/session domains
"""

from .channel import add_awgn, cfr_from_paths, complex_awgn, impulse_response, multipath_channel
from .modulation import bpsk_preamble, constellation, evm_db, qam16, qam16_demap, qam16_map
from .ofdm import LinkResult, ls_channel_estimate, ofdm_link, ofdm_rx, ofdm_tx

__all__ = [
    "add_awgn", "cfr_from_paths", "complex_awgn", "impulse_response", "multipath_channel",
    "bpsk_preamble", "constellation", "evm_db", "qam16", "qam16_demap", "qam16_map",
    "LinkResult", "ls_channel_estimate", "ofdm_link", "ofdm_rx", "ofdm_tx",
]
