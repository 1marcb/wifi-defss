# Datasets for Block E onward

Phase 1's real-data steps (1.24-1.27, 1.31, 1.42, Checkpoint H) need two public
datasets. Both require you to act -- accept terms or log in -- so they are not
downloaded automatically. Put them under the data folder (default
`%USERPROFILE%\wifi-csi-data`, outside OneDrive), then rerun the experiments.

```
%USERPROFILE%\wifi-csi-data\
    signfi\    dataset_lab_276_dl.mat  (start with this one)
    widar3\    <date>\<user>\*.dat  and the DFS *.mat files (any sub-folders)
```

## SignFi -- start here (Steps 1.24-1.27, 1.42, Checkpoint H)

- Page: https://github.com/yongsen/SignFi -- files are hosted on Box, linked from the README.
- **Terms of Use:** non-commercial research/education only; no copying, publishing or
  redistribution without the College of William and Mary's written approval; publications
  must acknowledge the source. Read and accept them yourself before downloading.
  Never commit these files (`.gitignore` already excludes `*.mat`).
- Files (sizes from the README):

| File | Size | Contents |
|---|---|---|
| `dataset_lab_276_dl.mat` | 1.44 GB | `csid_lab` (200, 30, 3, 5520), `label_lab`; 276 signs, lab, one user |
| `dataset_home_276.mat` | 1.37 GB | 276 signs, home, 2,760 instances, one user |
| `dataset_lab_276_ul.mat` | 1.33 GB | uplink, lab |
| `dataset_lab_150.mat` | 1.93 GB | 150 signs, lab, 7,500 instances, **five users** |

Download `dataset_lab_276_dl.mat` first (enough for Checkpoints E, G-real and H). Add
`dataset_home_276.mat` and `dataset_lab_150.mat` later if you want cross-environment
(lab vs home) and leave-one-user-out splits on real data.

SignFi is Intel 5300 CSI: 30 subcarrier groups x 3 antennas, 200 packets per instance,
nominal 5 ms packet interval. It ships **no per-packet timestamps**, so the
inter-packet histogram (Step 1.26) uses Widar3.0 instead.

Check it loads:

```powershell
python -c "from wifi_sensing.io import load_signfi; d = load_signfi(); print(d.csi.shape, d.csi_var)"
python -m experiments.block_e_real_data
```

## Widar3.0 (Steps 1.26, 1.31, real-data Block F)

- Project page: http://tns.thss.tsinghua.edu.cn/widar3.0/
- IEEE DataPort (free account; CC BY 4.0; DOI 10.21227/7znf-qp86):
  https://ieee-dataport.org/open-access/widar-30-wifi-based-activity-recognition-dataset
  Mirrors (Tsinghua Disk, Baidu Disk) are linked from the project page.
- It is very large (258k gesture instances). Download **one date folder** of raw CSI
  plus the matching DFS files, not the whole thing -- this laptop has ~30 GB free.
- Formats (project page): raw CSI `id-a-b-c-d-rX.dat` (X = receiver 1-6, Intel 5300,
  read through CSIKit); DFS `id-a-b-c-d.mat` = 6 x 121 x T (bins -60..60 Hz);
  BVP `id-a-b-c-d.mat` = 20 x 20 x T.
- **Verify before trusting:** the meaning of fields a-d (most code reads them as
  gesture-location-orientation-repetition; read `README_IEEE_DataPort.pdf`), and the
  gesture-ID mapping, which is reported to differ between collection dates. Some `.dat`
  files are empty (packet loss); the loader raises a clear error and the experiments skip them.

Then:

```powershell
python -m experiments.block_f_doppler     # Step 1.31 compares our DFS with theirs
```

## Others worth knowing (not needed for Phase 1)

UT-HAR, NTU-Fi HAR / HumanID (SenseFi benchmark), WiAR, WiMANS, CSI-Bench, eHealth CSI,
and MM-Fi (Phase 6 pose work). Verify sizes and licences at the source before citing.
