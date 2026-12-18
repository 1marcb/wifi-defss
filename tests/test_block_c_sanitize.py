"""Block C (Steps 1.13-1.18): impairments and phase sanitization."""

import numpy as np

from wifi_sensing.constants import wavelength
from wifi_sensing.sanitize import (fit_circle, phase_rmse, sanitize_conj, sanitize_linear,
                                   sanitize_linear_listing_8_1, sanitize_linear_lstsq, sanitize_linear_multi,
                                   sanitize_ratio)
from wifi_sensing.sim.array_sim import two_antenna_breathing_scene
from wifi_sensing.sim.impairments import add_impairments

FC = 5.8e9
LAM = wavelength(FC)
SUB_IDX = 2 * (np.arange(30) - 15)


def scene():
    return two_antenna_breathing_scene(FC, LAM, T=200, K=30)["H"]


def test_step_1_15_impairments_are_shared_across_antennas(rng):
    H = scene()
    Hd = add_impairments(H, rng, subcarrier_idx=SUB_IDX)
    np.testing.assert_allclose(Hd[:, :, 0] / H[:, :, 0], Hd[:, :, 1] / H[:, :, 1], atol=1e-12)


def test_step_1_14_raw_phase_is_destroyed(rng):
    H = scene()
    Hd = add_impairments(H, rng, subcarrier_idx=SUB_IDX)
    assert abs(phase_rmse(Hd[:, :, 0], H[:, :, 0]) - np.pi / np.sqrt(3)) < 0.1


def test_step_1_16_conj_and_ratio_cancel_impairments_exactly(rng):
    H = scene()
    Hd = add_impairments(H, rng, subcarrier_idx=SUB_IDX)
    np.testing.assert_allclose(sanitize_conj(Hd), sanitize_conj(H), atol=1e-12)
    np.testing.assert_allclose(sanitize_ratio(Hd), sanitize_ratio(H), atol=1e-12)


def test_conj_and_ratio_have_identical_phase(rng):
    Hd = add_impairments(scene(), rng, subcarrier_idx=SUB_IDX)
    np.testing.assert_allclose(np.angle(sanitize_conj(Hd)[:, :, 0] / sanitize_ratio(Hd)), 0, atol=1e-9)


def test_step_1_16_linear_detrending_removes_sto_noise_free(rng):
    H = scene()[:, :, 0]
    Hd = add_impairments(H, rng, subcarrier_idx=SUB_IDX)
    assert phase_rmse(sanitize_linear(Hd), sanitize_linear(H)) < 1e-6
    assert phase_rmse(sanitize_linear_lstsq(Hd), sanitize_linear_lstsq(H)) < 1e-6


def test_listing_8_1_as_printed_leaves_random_per_packet_phase(rng):
    """Documents the uncentred-index flaw in Listing 8.1 (see sanitize/linear.py)."""
    H = scene()[:, :, 0]
    Hd = add_impairments(H, rng, subcarrier_idx=SUB_IDX)
    assert phase_rmse(sanitize_linear_listing_8_1(Hd), sanitize_linear_listing_8_1(H)) > 1.0


def test_linear_detrending_destroys_time_of_flight():
    k = np.arange(30)
    H = np.exp(-2j * np.pi * k * 0.05)[None, :] * np.ones((4, 1))     # pure delay: phase linear in k
    out = sanitize_linear_lstsq(H)
    np.testing.assert_allclose(np.angle(out), 0, atol=1e-9)              # the true ToF is gone


def test_spotfi_common_slope_keeps_antenna_phase_differences(rng):
    K, M = 30, 3
    k = np.arange(K)
    aoa = np.exp(-1j * np.pi * np.sin(0.4) * np.arange(M))
    H = np.exp(-2j * np.pi * 0.03 * k)[:, None] * aoa[None, :]
    Hd = H * np.exp(-2j * np.pi * 0.07 * k)[:, None]                 # extra common ramp (STO)
    out = sanitize_linear_multi(Hd)
    np.testing.assert_allclose(np.angle(out[:, 1] / out[:, 0]), np.angle(aoa[1] / aoa[0]), atol=1e-9)


def test_ratio_never_returns_inf():
    H = np.ones((3, 4, 2), complex)
    H[:, 0, 1] = 0.0                                                    # nulled DC on the denominator
    assert np.isfinite(sanitize_ratio(H)).all()


def test_step_1_18_ratio_trajectory_is_a_circle():
    H = two_antenna_breathing_scene(FC, LAM, T=300, K=30)["H"]
    q = H[:, 10, 0] / H[:, 10, 1]
    c, r = fit_circle(q)
    assert np.max(np.abs(np.abs(q - c) - r)) / r < 1e-4
