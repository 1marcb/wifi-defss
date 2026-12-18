"""Block B (Steps 1.7-1.12): geometry, Fresnel zones, blind spots."""

import numpy as np

from wifi_sensing.constants import C, wavelength
from wifi_sensing.sim.geometry import (breathing, count_fringes, csi_from_geometry, default_static_taps,
                                       dominant_zone_period, expected_fringes, fresnel_ellipse, fresnel_normal,
                                       path_length, perpendicular_walk, sensitivity_map, subcarrier_freqs)

FC = 5.8e9
LAM = wavelength(FC)
P_TX, P_RX = np.array([0.0, 0.0]), np.array([4.0, 0.0])
SUBS = subcarrier_freqs(FC, 57)
STATIC = default_static_taps(P_TX, P_RX)


def test_step_1_7_bistatic_path_length():
    y = np.array([0.5, 1.0, 3.0])
    p = np.stack([np.full(3, 2.0), y], 1)
    np.testing.assert_allclose(path_length(p, P_TX, P_RX), 2 * np.sqrt(4 + y**2))


def test_bistatic_factor_only_reaches_two_far_from_the_link():
    def factor(y):
        p = np.array([2.0, y])
        n = fresnel_normal(p, P_TX, P_RX)
        return (path_length(p + 1e-5 * n, P_TX, P_RX)[0] - path_length(p, P_TX, P_RX)[0]) / 1e-5
    assert factor(0.5) < 0.6
    assert 1.95 < factor(20.0) <= 2.0


def test_step_1_8_static_only_csi_is_constant_in_time():
    traj = np.tile([[100.0, 100.0]], (5, 1))           # target far away -> dynamic path negligible
    H = csi_from_geometry(traj, P_TX, P_RX, FC, SUBS, STATIC, refl_gain=0.0)
    assert np.allclose(H, H[0])


def test_step_1_10_fringe_count_matches_half_wavelength_changes():
    t = np.linspace(0, 10, 2000)
    traj = perpendicular_walk(t)
    H = csi_from_geometry(traj, P_TX, P_RX, FC, SUBS, STATIC, refl_gain=0.5)
    k0 = SUBS.size // 2
    expected = expected_fringes(path_length(traj, P_TX, P_RX), C / SUBS[k0])
    assert abs(count_fringes(np.abs(H[:, k0])) - expected) <= 2


def test_fresnel_ellipse_has_constant_excess_path():
    for n in [1, 5, 20]:
        e = fresnel_ellipse(P_TX, P_RX, n, LAM)
        excess = path_length(e, P_TX, P_RX) - 4.0
        np.testing.assert_allclose(excess, n * LAM / 2, atol=1e-9)


def test_step_1_11_blind_spots_repeat_once_per_fresnel_zone():
    ys = np.linspace(0.3, 1.0, 1400)
    _, _, S = sensitivity_map(P_TX, P_RX, FC, SUBS, STATIC, (2.0, 2.0, 0.3, 1.0), n=(1, 1400), eps=0.002, refl_gain=0.5)
    period = dominant_zone_period(ys, S[:, 0], 2.0, P_TX, P_RX, C / FC)
    assert 0.9 < period < 1.1


def test_step_1_12_breathing_rate_recovered_at_a_good_spot():
    fs = 20.0
    t = np.arange(1200) / fs
    c = np.array([2.0, 1.14])
    chest = breathing(t, c, fresnel_normal(c, P_TX, P_RX), 5e-3, 0.25)
    a = np.abs(csi_from_geometry(chest, P_TX, P_RX, FC, SUBS, STATIC, refl_gain=0.5)[:, 28])
    spec = np.abs(np.fft.rfft((a - a.mean()) * np.hanning(a.size)))
    f = np.fft.rfftfreq(a.size, 1 / fs)
    assert abs(f[np.argmax(spec)] - 0.25) < 0.02
