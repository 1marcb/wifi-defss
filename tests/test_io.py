"""io/ layer: dataset loaders tested on synthetic files in the real formats (v5 and v7.3 .mat)."""

import types

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from wifi_sensing.io import (clean_timestamps, load_signfi, load_widar_dfs, parse_widar_filename, to_canonical,
                             unwrap_counter)
from wifi_sensing.io import csi_reader


def _signfi_array(rng, n=4):
    return (rng.standard_normal((200, 30, 3, n)) + 1j * rng.standard_normal((200, 30, 3, n))).astype(np.complex64)


def test_signfi_v7_mat_loads_to_canonical_layout(tmp_path, rng):
    arr = _signfi_array(rng)
    p = tmp_path / "dataset_lab_276_dl.mat"
    savemat(p, {"csid_lab": arr, "label_lab": np.arange(1, 5)[:, None]})
    d = load_signfi(p)
    assert d.csi.shape == (4, 200, 30, 3)
    np.testing.assert_allclose(d.csi[2, 10, 5, 1], arr[10, 5, 1, 2])
    assert d.csi_var == "csid_lab" and d.labels.tolist() == [1, 2, 3, 4]


def test_signfi_cache_is_memory_mapped_and_identical(tmp_path, rng):
    arr = _signfi_array(rng, n=3)
    p = tmp_path / "dataset_lab_276_dl.mat"
    savemat(p, {"csid_lab": arr, "label_lab": np.arange(3)[:, None]})
    first = load_signfi(p)                                   # parses the .mat, writes the cache
    second = load_signfi(p)                                  # memory-maps the cache
    assert isinstance(second.csi, np.memmap) and second.csi.flags.c_contiguous
    np.testing.assert_array_equal(np.asarray(second.csi), first.csi)
    assert second.csi_var == "csid_lab" and second.labels.tolist() == [0, 1, 2]


def test_signfi_v73_hdf5_mat_loads(tmp_path, rng):
    """MATLAB v7.3 = HDF5: axes reversed, complex as a ('real','imag') compound."""
    arr = _signfi_array(rng, n=3)
    p = tmp_path / "dataset_home_276.mat"
    with h5py.File(p, "w", userblock_size=512) as f:
        cdt = np.dtype([("real", "<f4"), ("imag", "<f4")])
        rev = arr.T                                                      # what MATLAB writes (column-major)
        c = np.empty(rev.shape, cdt)
        c["real"], c["imag"] = rev.real, rev.imag
        f.create_dataset("csid_home", data=c)
        f.create_dataset("label_home", data=np.arange(3, dtype=float)[None, :])
    with open(p, "r+b") as fh:
        fh.write(b"MATLAB 7.3 MAT-file, Platform: GLNXA64".ljust(116, b" "))
    d = load_signfi(p)
    assert d.csi.shape == (3, 200, 30, 3)
    np.testing.assert_allclose(d.csi[1, 7, 3, 2], arr[7, 3, 2, 1], rtol=1e-6)


def test_to_canonical_finds_axes_by_size(rng):
    arr = rng.standard_normal((30, 200, 7, 3))                          # oddly ordered file
    assert to_canonical(arr).shape == (7, 200, 30, 3)


def test_missing_dataset_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="docs/datasets.md"):
        load_signfi(tmp_path / "nope.mat")


def test_widar_filename_parser():
    n = parse_widar_filename("user1-5-4-2-15-r5.dat")
    assert (n.user, n.gesture, n.location, n.orientation, n.repetition, n.receiver) == ("user1", 5, 4, 2, 15, 5)
    assert parse_widar_filename("user3-1-2-3-4.mat").receiver is None


def test_widar_dfs_loader(tmp_path, rng):
    p = tmp_path / "user1-1-1-1-1.mat"
    savemat(p, {"doppler_spectrum": rng.random((6, 121, 40))})
    dfs, freqs = load_widar_dfs(p)
    assert dfs.shape == (6, 121, 40) and freqs[0] == -60 and freqs[-1] == 60


def test_widar_dfs_matlab_bin_order_is_resorted(tmp_path):
    from wifi_sensing.io.widar import DFS_FREQS, DFS_FREQS_FILE_ORDER
    stored = np.broadcast_to(DFS_FREQS_FILE_ORDER[None, :, None], (6, 121, 5)).copy()   # value = its frequency
    p = tmp_path / "user1-1-1-1-1.mat"
    savemat(p, {"doppler_spectrum": stored})
    dfs, freqs = load_widar_dfs(p)
    np.testing.assert_array_equal(dfs[0, :, 0], DFS_FREQS)


def test_gesture_ids_depend_on_date():
    from wifi_sensing.io import gesture_name
    assert gesture_name("20181128", "user6", 4) == "Draw-O(H)"
    assert gesture_name("20181109", "user1", 4) == "Slide"
    assert gesture_name("20181112", "user1", 0) == "Draw-0"
    assert gesture_name("20181208", "user3", 3) == "Clap"


def test_intel_timestamp_unwrap_and_cleaning():
    period = 2**32 * 1e-6
    ts = np.array([period - 0.002, period - 0.001, 0.0005, 0.0015])
    np.testing.assert_allclose(np.diff(unwrap_counter(ts, period)), [0.001, 0.0015, 0.001], atol=1e-9)
    csi, t = clean_timestamps(np.arange(4)[:, None], np.array([0.2, 0.1, 0.1, 0.3]))
    assert t.tolist() == [0.1, 0.2, 0.3] and csi[:, 0].tolist() == [1, 0, 3]


def test_load_csi_converts_csikit_frames(monkeypatch, rng):
    """The CSIKit wrapper: (K, rx, tx) frames -> (T, K, M), odd-shaped frames dropped, Intel wrap undone."""
    frames = [types.SimpleNamespace(csi_matrix=rng.standard_normal((30, 3, 2)) + 0j) for _ in range(5)]
    frames[2] = types.SimpleNamespace(csi_matrix=np.zeros((30, 2, 2), complex))
    period = 2**32 * 1e-6
    data = types.SimpleNamespace(frames=frames, timestamps=[period - 0.002, period - 0.001, 0.0, 0.0005, 0.0015],
                                 chipset="iwl5300")

    class IWLBeamformReader:
        def read_file(self, path, scaled=True):
            return data

    monkeypatch.setattr("CSIKit.reader.get_reader", lambda path: IWLBeamformReader())
    rec = csi_reader.load_csi("fake.csv")                    # non-.dat path -> CSIKit branch
    assert rec.csi.shape == (4, 30, 3)
    assert rec.meta["dropped_shape_mismatch"] == 1
    assert np.all(np.diff(rec.timestamps) > 0)
