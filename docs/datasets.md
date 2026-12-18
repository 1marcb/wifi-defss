# Datasets for Block E onward

Phase 1's real-data steps use two public datasets, stored outside OneDrive and git in
`%USERPROFILE%\wifi-csi-data` (override with `WIFI_CSI_DATA`).

```
%USERPROFILE%\wifi-csi-data\
    signfi\    dataset_lab_276_dl.mat          downloaded 2026-12-18 (1.44 GB)
               dataset_lab_276_dl.csi.npy      memory-mapped cache written on first load (0.8 GB)
    widar3\    20181128\user6\*.dat            downloaded 2026-12-18 (4,500 captures, 1.2 GB)
               DFSExtractionCode\              the authors' MATLAB DFS code + sample data
               features_20181128.npz           real-data feature cache (Block F)
               _downloads\                     the original zips (safe to delete)
```

## SignFi (Steps 1.24-1.27)

- Page: https://github.com/yongsen/SignFi. Files are on Box; the direct download used was
  `https://wm1693.app.box.com/index.php?rm=box_download_shared_file&shared_name=<share id>&file_id=f_<file id>`
  (the file id is in the share page's HTML as `"typedID":"f_..."`).
- **Terms of Use:** non-commercial research/education only; no copying, publishing or
  redistribution without the College of William and Mary's written approval; publications
  must acknowledge the source. Never commit these files (`.gitignore` excludes `*.mat`, `*.npy`).
- `dataset_lab_276_dl.mat`: `csid_lab` (200 packets, 30 subcarriers, 3 antennas, 5,520 instances),
  `label_lab` (276 signs), one user, lab. Other files (home, uplink, 150 signs x 5 users) are
  listed on the README if you want cross-environment / cross-user splits later.
- No per-packet timestamps (nominal 5 ms interval).

### Finding: SignFi's stored CSI is not physically coherent

Real CSI is smooth across adjacent subcarriers and adjacent packets. Within a recording,
adjacent-sample |CSI| correlation is about **0.22** for SignFi's `csid_lab`, versus about
**0.8** for Widar3.0's raw Intel 5300 captures (`wifi_sensing.features.coherence_check`). The
loader reproduces the file's bytes exactly (checked by decoding the MAT-v5 stream without
SciPy), and no re-ordering of the axes fixes it, so the oddity is in the stored values; they
cluster near multiples of 32 in half-scale units, consistent with a bit-misaligned unpacking
upstream (not confirmed). Use SignFi for classification (a fixed distortion is still
learnable); use Widar3.0's raw captures for anything that needs physical phase (MUSIC, SpotFi).

## Widar3.0 (Steps 1.26, 1.31, 1.33-1.34, 1.42, Checkpoint H)

- Project page: http://tns.thss.tsinghua.edu.cn/widar3.0/ ; IEEE DataPort (login, CC BY 4.0,
  DOI 10.21227/7znf-qp86). Used here: the **Tsinghua Cloud** mirror
  `https://cloud.tsinghua.edu.cn/d/2760bb9557ca4d09a74d/` -- no login. Its public API lists folders:
  `.../api/v2.1/share-links/2760bb9557ca4d09a74d/dirents/?path=/CSI/` and downloads with
  `.../d/2760bb9557ca4d09a74d/files/?p=%2FCSI%2F<date>.zip&dl=1`.
- Mirror contents: `CSI/<date>.zip` per collection date (1.0-9.2 GB each), `BVP/BVP.zip`
  (0.4 GB, all dates), `DFSExtractionCode.zip`, `BVPExtractionCode.zip`, `README.pdf`.
  **Precomputed DFS is not on the mirror** ("accessed from our FTP"), so Step 1.31 validates
  against a port of the authors' `get_doppler_spectrum.m` instead.
- Downloaded date **20181128** (smallest, 1.03 GB): room 2 (hall), user 6, gestures
  1 Push&Pull, 2 Sweep, 3 Clap, 4 Draw-O(H), 5 Draw-Zigzag(H), 6 Draw-N(H); 5 torso locations
  x 5 face orientations x 5 repetitions x 6 receivers = 4,500 captures, 1 kHz, 20 MHz (ch. 165).
- From the README (now encoded in `wifi_sensing/io/widar.py`):
  - file name `id-a-b-c-d-rX.dat`: a = gesture, b = torso location, c = face orientation,
    d = repetition, X = receiver;
  - **gesture IDs differ by date** -- use `gesture_name(date, user, id)`;
  - DFS files: 6 x 121 x T at 1000 Hz, bins stored as [0..60, -60..-1] by the reference code
    (the loader re-sorts them);
  - known empty files are listed in the README's bug notice.
- Raw captures are read by our own Intel 5300 parser (`io/intel5300.py`): CSIKit's reader
  crashes under NumPy 2 on these files (it relies on `np.int8()` wrapping out-of-range ints).

To add another date (e.g. 20181109: room 1, three users, for leave-one-user-out):
download `CSI/20181109.zip` from the mirror into `widar3\_downloads\`, extract it into
`widar3\`, and set `WIDAR_DATE` in `experiments/block_f_doppler.py`.

## Others worth knowing (not needed for Phase 1)

UT-HAR, NTU-Fi HAR / HumanID (SenseFi benchmark), WiAR, WiMANS, CSI-Bench, eHealth CSI,
and MM-Fi (Phase 6 pose work). Verify sizes and licences at the source before citing.
