"""Block A (Steps 1.1-1.6): OFDM and the origin of CSI. Ground truth: FFT of the channel taps."""

import numpy as np

from wifi_sensing.constants import (INTEL5300_SUBCARRIERS_20MHZ, active_mask, active_subcarriers, fft_bins)
from wifi_sensing.sim import (evm_db, multipath_channel, ofdm_link, ofdm_rx, ofdm_tx, qam16, qam16_demap,
                              qam16_map)

TAPS = {0: 1.0 + 0j, 3: 0.5 * np.exp(1j * 1.1)}


def test_step_1_1_qam16_unit_power_and_gray_roundtrip(rng):
    bits = rng.integers(0, 2, 4 * 5000)
    sym = qam16_map(bits)
    assert abs(np.mean(np.abs(sym) ** 2) - 1.0) < 0.03
    assert np.array_equal(qam16_demap(sym), bits)
    # Gray coding: horizontally adjacent points differ in exactly one bit
    a, b = qam16_demap(np.array([(-3 + 1j) / np.sqrt(10)])), qam16_demap(np.array([(-1 + 1j) / np.sqrt(10)]))
    assert np.sum(a != b) == 1


def test_step_1_2_cyclic_prefix_is_copy_of_tail(rng):
    x = ofdm_tx(qam16(64, rng), 16)
    assert x.size == 80
    np.testing.assert_allclose(x[:16], x[-16:])


def test_step_1_5_channel_estimate_matches_truth(rng):
    """Textbook Listing 6.2 -- the first entry in the test suite, made statistically sound.

    As printed, `np.allclose(H_hat, FFT(h), rtol=0.05)` requires ALL 64 bins within 5 %.
    With a 16-QAM preamble the LS noise on bin k is scaled by 1/|X[k]| (inner points:
    2.2x), and on a faded bin (|H| ~ 0.5) the relative-error std is itself ~5 % at
    40 dB -- so the printed assertion passes for only ~29 % of random seeds. We
    assert the median relative error (the number Listing 6.1 prints) instead; the
    exact noise-floor test below is the rigorous check.
    """
    N, N_CP = 64, 16
    X = qam16(N, rng)
    y, h = multipath_channel(ofdm_tx(X, N_CP), TAPS, 40, rng)
    H_hat = ofdm_rx(y, N_CP, N) / X
    H_true = np.fft.fft(h, N)
    assert np.median(np.abs(H_hat - H_true) / np.abs(H_true)) < 0.02


def test_step_1_5_error_sits_at_the_noise_floor():
    """Stronger than rtol: the LS error variance must equal the predicted per-bin noise variance."""
    ratios = []
    for seed in range(30):
        r = ofdm_link(TAPS, 25.0, np.random.default_rng(seed), active=active_mask("ht20"), n_data=1)
        a = r.active
        ratios.append(np.mean(np.abs(r.H_hat[a] - r.H_true[a]) ** 2) / r.noise_var_bin)
    assert 0.85 < np.mean(ratios) < 1.15


def test_step_1_6_null_subcarriers_give_nan_not_inf():
    r = ofdm_link(TAPS, 30.0, np.random.default_rng(0), active=active_mask("ht20"))
    assert np.isnan(r.H_hat[~r.active]).all()
    assert np.isfinite(r.H_hat[r.active]).all()


def test_step_1_6_removing_or_exceeding_prefix_causes_isi():
    act = active_mask("ht20")

    def evm(taps, ncp):
        r = ofdm_link(taps, 35.0, np.random.default_rng(3), 64, ncp, n_data=30, active=act)
        return evm_db(r.data_eq[:, act], r.data_tx[:, act])

    good = evm(TAPS, 16)
    assert good < -25
    assert evm(TAPS, 0) > good + 10
    assert evm({**TAPS, 20: 0.4}, 16) > good + 10


def test_step_1_6_two_tap_channel_has_delay_many_nulls():
    from scipy.signal import argrelmin
    for D in range(1, 9):
        h = np.zeros(D + 1, complex)
        h[0], h[D] = 1.0, 0.8
        Hm = np.abs(np.fft.fft(h, 64))
        assert argrelmin(np.concatenate([Hm, Hm[:1]]), mode="wrap")[0].size == D


def test_numerology_and_fft_ordering():
    assert active_subcarriers("ht20").size == 56
    assert active_subcarriers("ht40").size == 114
    assert active_subcarriers("vht80").size == 242
    assert 0 not in active_subcarriers("ht20")
    assert fft_bins(np.array([-1, 0, 1]), 64).tolist() == [63, 0, 1]
    assert INTEL5300_SUBCARRIERS_20MHZ.size == 30
