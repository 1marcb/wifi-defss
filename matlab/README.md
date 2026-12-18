# MATLAB cross-checks (optional)

The project is built in Python. MATLAB is used **only** to cross-check results against
toolbox implementations and to read the field's reference code (textbook Chapter 3,
Appendix B). None of these scripts is ever the only path to a checkpoint.

| Script | Checks | Needs |
|---|---|---|
| `crosscheck_ofdm_wlan.m` | Block A: hand-built OFDM simulator vs a standards-compliant 802.11n HT-LTF channel estimate | WLAN Toolbox |
| `crosscheck_music.m` | Block G: our MUSIC vs `phased.MUSICEstimator` with spatial smoothing | Phased Array System Toolbox |

**Access (Section 14.4):** first check whether your university has a campus-wide
MATLAB license that includes WLAN and Phased Array toolboxes. Do **not** buy a license
for this project: the Student Suite excludes both toolboxes. With no access, note in your
write-up that the MATLAB cross-checks were not performed. Octave can run the legacy
parsers (e.g. `read_bf_file.m`) but not these toolbox scripts.

To compare numbers, export from Python with `scipy.io.savemat` and load in MATLAB, or the
reverse with `wifi_sensing.io.load_variables` (handles v7.3/HDF5 files too).
