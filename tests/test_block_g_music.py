"""Block G (Steps 1.35-1.41): steering vectors, MUSIC, order selection, coherent sources, smoothing."""

import numpy as np

from wifi_sensing.array import (bartlett_spectrum, find_doa_peaks, half_power_beamwidth_deg, mdl_order,
                                music_spectrum, resolved, sample_covariance, spatial_smooth, steering_vector)
from wifi_sensing.sim.array_sim import ula_snapshots


def test_step_1_35_steering_vector_phase_step():
    th = np.deg2rad(30)
    a = steering_vector(th, 4, 0.5)
    np.testing.assert_allclose(np.angle(a[1:] / a[:-1]), -np.pi * np.sin(th))
    np.testing.assert_allclose(np.abs(a), 1)


def test_half_wavelength_is_unambiguous_and_lambda_aliases():
    th = np.deg2rad(30)
    assert np.allclose(steering_vector(th, 3, 1.0), steering_vector(-th, 3, 1.0))
    assert not np.allclose(steering_vector(th, 3, 0.5), steering_vector(-th, 3, 0.5))


def test_beamwidth_m3_is_36_2_degrees():
    assert abs(half_power_beamwidth_deg(3) - 36.2) < 0.1


def test_step_1_38_music_lands_on_true_angles(rng):
    X, _ = ula_snapshots([-20, 35], 3, 500, 20, rng)
    th, P = music_spectrum(sample_covariance(X), n_sources=2)
    np.testing.assert_allclose(find_doa_peaks(th, P, 2), [-20, 35], atol=0.5)


def test_mdl_counts_sources(rng):
    for L, ang in [(1, [10]), (2, [-20, 35])]:
        X, _ = ula_snapshots(ang, 4, 500, 15, rng)
        assert mdl_order(np.linalg.eigvalsh(sample_covariance(X)), 500) == L


def test_step_1_39_music_resolves_inside_the_beamwidth(rng):
    X, _ = ula_snapshots([-6, 6], 3, 500, 20, rng)
    R = sample_covariance(X)
    th, P = music_spectrum(R, n_sources=2)
    thb, B = bartlett_spectrum(R)
    assert resolved(th, P, [-6, 6])
    assert not resolved(thb, B, [-6, 6])


def test_step_1_40_coherent_sources_break_music_and_fb_repairs(rng):
    X, _ = ula_snapshots([-20, 35], 3, 500, 20, rng, coherent=True)
    R = sample_covariance(X)
    w = np.sort(np.linalg.eigvalsh(R))[::-1]
    assert w[1] / w[0] < 1e-2                                            # signal part has rank 1
    th, P = music_spectrum(R, n_sources=2)
    assert not np.allclose(find_doa_peaks(th, P, 2), [-20, 35], atol=2)
    th, P = music_spectrum(spatial_smooth(R, 3, forward_backward=True), n_sources=2)
    np.testing.assert_allclose(find_doa_peaks(th, P, 2), [-20, 35], atol=1)


def test_step_1_41_forward_smoothing_restores_rank(rng):
    X, _ = ula_snapshots([-20, 35], 6, 500, 30, rng, coherent=True)
    Rs = spatial_smooth(sample_covariance(X), 4, forward_backward=False)   # P = 3 subarrays of 4
    w = np.sort(np.linalg.eigvalsh(Rs))[::-1]
    assert w[1] / w[0] > 0.05
    th, P = music_spectrum(Rs, n_sources=2)
    np.testing.assert_allclose(find_doa_peaks(th, P, 2), [-20, 35], atol=1)
