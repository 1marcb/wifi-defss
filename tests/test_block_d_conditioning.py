"""Block D (Steps 1.19-1.23): resampling, Hampel, static removal, filters, the full chain."""

import numpy as np
import pytest

from wifi_sensing.features import (bandpass, condition, frequency_response, hampel, mean_subtract,
                                   pca_remove_static, resample_uniform)
from wifi_sensing.features.hampel import MAD_SCALE


def test_step_1_19_resampling_is_exact_for_linear_signals(rng):
    t = np.sort(rng.uniform(0, 10, 300))
    x = (2 + 3j) * t + 1
    xu, tu = resample_uniform(x, t, 20.0)
    np.testing.assert_allclose(xu, (2 + 3j) * tu + 1, atol=1e-9)
    assert np.allclose(np.diff(tu), 0.05)


def test_step_1_19_rejects_non_increasing_timestamps():
    with pytest.raises(ValueError):
        resample_uniform(np.ones(3), np.array([0.0, 0.0, 1.0]), 10.0)


def test_step_1_20_hampel_matches_its_definition():
    x = np.array([1.0, 2, 3, 4, 100, 6, 7, 8, 9])
    out, flagged = hampel(x[:, None], window=5, n_sigma=3.0)
    i = 4
    win = x[i - 2:i + 3]
    med = np.median(win)
    mad = np.median(np.abs(win - med))
    assert abs(x[i] - med) > 3 * MAD_SCALE * mad
    assert flagged[i, 0] and out[i, 0] == med
    assert not flagged[[0, 1, 2, 3, 5, 6, 7, 8], 0].any()


def test_step_1_20_hampel_catches_spikes(rng):
    x = rng.standard_normal((5000, 3))
    spikes = rng.random(x.shape) < 0.01
    dirty = x + spikes * 15.0
    out, flagged = hampel(dirty, window=11, n_sigma=3.0)
    assert np.mean(flagged[spikes]) > 0.97
    # replaced samples land back near the clean signal
    assert np.sqrt(np.mean((out - x) ** 2)) < 0.25 * np.sqrt(np.mean((dirty - x) ** 2))


def test_hampel_false_alarms_shrink_with_window():
    """A MAD from only 11 samples is noisy, so '3 sigma' fires ~10x the Gaussian 0.27 %."""
    x = np.random.default_rng(0).standard_normal((100_000, 1))
    fa = {w: hampel(x, window=w)[1].mean() for w in (5, 11, 31)}
    assert fa[5] > fa[11] > fa[31]
    assert fa[11] < 0.04 and fa[31] < 0.015


def test_step_1_21_static_removal_methods_remove_a_constant_offset(rng):
    dyn = np.sin(2 * np.pi * 0.3 * np.arange(1000) / 20)[:, None] * rng.uniform(0.5, 1, 8)[None, :]
    amp = 10.0 + dyn
    np.testing.assert_allclose(mean_subtract(amp).mean(0), 0, atol=1e-9)
    out, sv = pca_remove_static(amp, n_drop=0, return_sv=True)
    np.testing.assert_allclose(out.mean(0), 0, atol=1e-9)
    assert sv[0] / sv[1] > 1e3                                          # rank-1 dynamic part


@pytest.mark.parametrize("fs,band", [(10.0, (0.15, 0.5)), (200.0, (2.0, 60.0))])
def test_step_1_22_butterworth_passes_band_and_rejects_outside(fs, band):
    w, mag = frequency_response(fs, *band, order=4)
    mid = np.sqrt(band[0] * band[1])
    assert abs(np.interp(mid, w, mag)) < 0.5
    assert abs(np.interp(band[0], w, mag) + 3.01) < 0.2                # -3 dB at the corners
    assert np.interp(band[1] * 2.5 if band[1] * 2.5 < fs / 2 else fs / 2 * 0.99, w, mag) < -20
    t = np.arange(int(200 * fs)) / fs
    out = bandpass(np.sin(2 * np.pi * mid * t), fs, *band)
    sl = slice(len(t) // 4, -len(t) // 4)
    assert abs(np.std(out[sl]) / np.std(np.sin(2 * np.pi * mid * t[sl])) - 1) < 0.05


def test_step_1_23_full_chain_recovers_breathing():
    from experiments.block_d_conditioning import FS_NOM, breathing_recording
    H, t, _ = breathing_recording(seed=5)
    out = condition(H, t, fs_target=FS_NOM, band=(0.15, 0.5))
    k = int(np.argmax(np.var(out, axis=0)))
    x = out[int(30 * FS_NOM):-int(30 * FS_NOM), k]
    f = np.fft.rfftfreq(x.size, 1 / FS_NOM)
    assert abs(f[np.argmax(np.abs(np.fft.rfft(x * np.hanning(x.size))))] - 0.25) < 0.01
