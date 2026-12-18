"""Block F (Steps 1.28-1.34): STFT, Doppler profiles, features and honest evaluation."""

import numpy as np
from scipy.signal import stft as scipy_stft

from wifi_sensing.features import (FEATURE_NAMES, deflection_snr, dfs_pipeline, dfs_profile, dfs_similarity,
                                   extract_features, ridge_frequency, stft)
from wifi_sensing.models import SPLITS, evaluate, evaluate_all_splits, make_svm, split_indices
from wifi_sensing.sim import activity


def test_step_1_28_stft_matches_scipy(rng):
    x = rng.standard_normal(1000) + 1j * rng.standard_normal(1000)
    f1, t1, Z1 = stft(x, 100.0, nperseg=64, noverlap=48)
    f2, t2, Z2 = scipy_stft(x, 100.0, nperseg=64, noverlap=48, boundary=None, padded=False, return_onesided=False)
    np.testing.assert_allclose(Z1, np.fft.fftshift(Z2, axes=0), atol=1e-12)
    np.testing.assert_allclose(t1, t2)


def test_step_1_29_dfs_finds_doppler_with_correct_sign(rng):
    fs, T = 200.0, 2000
    t = np.arange(T) / fs
    for f0 in [+23.0, -15.0]:
        X = np.exp(2j * np.pi * f0 * t)[:, None] * np.exp(1j * rng.uniform(0, 6, 10))[None, :]
        X = X + 0.3 * (rng.standard_normal((T, 10)) + 1j * rng.standard_normal((T, 10)))
        f, _, S = dfs_profile(X, fs, nperseg=128)
        assert np.all(np.abs(ridge_frequency(f, S) - f0) <= (f[1] - f[0]))


def test_step_1_30_averaging_gain_scales_as_sqrt_k():
    rng = np.random.default_rng(0)
    fs, T, f0 = 200.0, 2000, 20.0
    t = np.arange(T) / fs
    Ks, snr = [1, 4, 16], {1: [], 4: [], 16: []}
    for _ in range(8):
        X = 0.3 * np.exp(1j * (2 * np.pi * f0 * t[:, None] + rng.uniform(0, 6, 16)[None, :]))
        X = X + (rng.standard_normal((T, 16)) + 1j * rng.standard_normal((T, 16))) / np.sqrt(2)
        for K in Ks:
            f, _, S = dfs_profile(X[:, :K], fs, nperseg=128, noverlap=64)
            snr[K].append(deflection_snr(f, S, (19, 21), (40, 95)))
    slope = np.polyfit(np.log(Ks), np.log([np.mean(snr[K]) for K in Ks]), 1)[0]
    assert 0.4 < slope < 0.6


def test_step_1_31_dfs_similarity_metric():
    f = np.linspace(-60, 60, 121)
    t = np.linspace(0, 2, 50)
    S = np.exp(-((f[:, None] - 20 * np.sin(2 * np.pi * t[None, :])) ** 2) / 20)
    assert dfs_similarity(f, t, S, f, t, S) > 0.999
    assert dfs_similarity(f, t, S, f, t, S[::-1]) < 0.5                  # mirrored Doppler is different


def test_widar_reference_dfs_port_finds_a_doppler_tone():
    """The get_doppler_spectrum.m port must put a +25 Hz path-length rate at +25 Hz."""
    from wifi_sensing.features.doppler import widar_reference_dfs
    rng = np.random.default_rng(0)
    fs, T = 1000.0, 1500
    t = np.arange(T) / fs
    static = rng.standard_normal((1, 30, 3)) + 1j * rng.standard_normal((1, 30, 3)) + 3
    dyn = 0.2 * np.exp(-2j * np.pi * 25.0 * t)[:, None, None] * np.exp(1j * rng.uniform(0, 6, (1, 30, 3)))
    csi = static + dyn + 0.01 * (rng.standard_normal((T, 30, 3)) + 1j * rng.standard_normal((T, 30, 3)))
    f, S = widar_reference_dfs(csi, fs)
    assert S.shape == (121, T) and np.allclose(S.sum(0), 1)
    peak = f[np.argmax(S[:, 300:1200].mean(1))]
    assert abs(abs(peak) - 25) <= 1


def test_step_1_32_features_have_documented_length():
    f = np.linspace(-80, 80, 129)
    S = np.random.default_rng(0).random((129, 30))
    assert extract_features(f, S).shape == (len(FEATURE_NAMES),)


def test_step_1_34_evaluation_exposes_a_leaky_split():
    """Features that fingerprint the RECORDING look great on random frames and fail across groups."""
    rng = np.random.default_rng(0)
    n_rec, per = 60, 8
    rec_fp = rng.standard_normal((n_rec, 5)) * 3                         # recording fingerprint
    rec_label = rng.integers(0, 3, n_rec)
    rec_user = np.arange(n_rec) % 4
    X = np.repeat(rec_fp, per, 0) + 0.1 * rng.standard_normal((n_rec * per, 5))
    y = np.repeat(rec_label, per)
    users = np.repeat(rec_user, per)
    leaky = evaluate(make_svm, X, y, split_indices("kfold", len(y)), ["a", "b", "c"])
    honest = evaluate(make_svm, X, y, split_indices("logo", len(y), users), ["a", "b", "c"])
    assert leaky.acc_mean > 0.9
    assert honest.acc_mean < 0.6


def test_activity_dataset_runs_through_the_pipeline():
    room, user = activity.make_rooms()[0], activity.USERS[0]
    rng = np.random.default_rng(0)
    for act in ["empty", "walk"]:
        csi, t = activity.simulate_recording(act, room, user, 0, 0, rng)
        assert csi.shape[1:] == (30, 3) and np.all(np.diff(t) > 0)
        f, tt, S = dfs_pipeline(csi, t, activity.FS, band=(2.0, 80.0), nperseg=128, noverlap=112, fmax=80)
        assert np.isfinite(S).all()


def test_all_five_splits_are_defined():
    assert [s[0] for s in SPLITS] == ["Random over frames (leaky)", "Leave-one-session-out", "Leave-one-user-out",
                                      "Leave-one-room-out", "Leave-one-orientation-out"]
    rng = np.random.default_rng(1)
    n = 120
    groups = {k: rng.integers(0, 3, n) for k in ["session", "user", "room", "orientation"]}
    res = evaluate_all_splits(make_svm, rng.standard_normal((n, 4)), rng.integers(0, 2, n), groups, ["x", "y"])
    assert len(res) == 5
