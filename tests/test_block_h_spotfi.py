"""Block H (Steps 1.43-1.47): SpotFi joint angle-delay estimation."""

import numpy as np

from wifi_sensing.array import (cluster_peaks, direct_path_likelihood, find_peaks_2d, joint_steering_vector,
                                spotfi_music, spotfi_smoothed_matrix)
from wifi_sensing.sim.array_sim import spotfi_csi, spotfi_packets

DF = 1.25e6
THETAS = np.deg2rad(np.linspace(-90, 90, 181))
TAUS = np.arange(0, 201) * 1e-9


def test_step_1_44_smoothed_matrix_is_30_by_32():
    assert spotfi_smoothed_matrix(np.ones((3, 30), complex)).shape == (30, 32)


def test_step_1_43_kronecker_order_single_path():
    H = spotfi_csi([25.0], [70e-9], [1.0], df=DF)
    col = spotfi_smoothed_matrix(H)[:, 0]
    np.testing.assert_allclose(col, joint_steering_vector(np.deg2rad(25), 70e-9, 2, 15, df=DF), atol=1e-12)
    P, _ = spotfi_music(H, TAUS, THETAS, n_paths=1, df=DF)
    i, j = np.unravel_index(np.argmax(P), P.shape)
    assert (round(np.rad2deg(THETAS[i])), round(TAUS[j] * 1e9)) == (25, 70)


def test_step_1_45_three_paths_recovered(rng):
    ang, dly = [-30.0, 15.0, 45.0], [20e-9, 65e-9, 120e-9]
    H = spotfi_packets(ang, dly, [1.0, 0.7j, 0.5], 1, 25.0, rng, df=DF, gain_jitter=0.0)[0]
    P, _ = spotfi_music(H, TAUS, THETAS, n_paths=3, df=DF)
    pk = find_peaks_2d(P, THETAS, TAUS, 3)
    for a, d in zip(ang, dly):
        dist = np.min(np.abs(pk[:, 0] - a) / 2 + np.abs(pk[:, 1] - d * 1e9) / 3)
        assert dist <= 1.0


def test_step_1_46_same_angle_different_delay_is_separated(rng):
    H = spotfi_packets([20.0, 20.0], [30e-9, 90e-9], [1.0, 0.8j], 1, 25.0, rng, df=DF, gain_jitter=0.0)[0]
    P, _ = spotfi_music(H, TAUS, THETAS, n_paths=2, df=DF)
    pk = find_peaks_2d(P, THETAS, TAUS, 2)
    np.testing.assert_allclose(sorted(pk[:, 1]), [30, 90], atol=3)


def test_step_1_46_same_delay_needs_three_antenna_window_with_fb(rng):
    H = spotfi_packets([-25.0, 30.0], [50e-9, 50e-9], [1.0, 0.8j], 1, 25.0, rng, df=DF, gain_jitter=0.0)[0]
    P, _ = spotfi_music(H, TAUS, THETAS, n_paths=2, df=DF, n_ant_win=3, forward_backward=True)
    pk = find_peaks_2d(P, THETAS, TAUS, 2)
    np.testing.assert_allclose(sorted(pk[:, 0]), [-25, 30], atol=2)


def test_step_1_47_likelihood_prefers_stable_early_cluster():
    rng = np.random.default_rng(0)
    direct = np.column_stack([10 + 0.3 * rng.standard_normal(10), 5 + 1 * rng.standard_normal(10)])
    refl = np.column_stack([-35 + 5 * rng.standard_normal(10), 60 + 10 * rng.standard_normal(10)])
    peaks = np.vstack([direct, refl])
    labels = cluster_peaks(peaks, n_clusters=2)
    clusters, best = direct_path_likelihood(peaks, labels)
    assert abs(clusters[best]["theta"] - 10) < 1
