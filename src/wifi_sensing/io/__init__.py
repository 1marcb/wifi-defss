"""Readers -- the ONLY hardware-aware layer in the project (Section 3.9, 5.3).

Everything here converts a file format into the project-wide convention:

    csi        complex ndarray (T, K, M) = (packets, subcarriers, antennas)
    timestamps float ndarray (T,), seconds, strictly increasing

Nothing outside io/ may know which card, firmware or dataset produced the data.
Keeping that boundary clean is what lets Phase 1 code run unchanged in Phase 3.
"""

from .csi_reader import CSIRecording, clean_timestamps, load_csi, unwrap_counter
from .matfile import list_variables, load_variables
from .signfi import SIGNFI_FILES, SIGNFI_FS, SignFiData, load_signfi, signfi_path, to_canonical
from .widar import (DFS_FREQS, GESTURES, WIDAR_FS, find_widar_files, load_widar_bvp, load_widar_csi, load_widar_dfs,
                    parse_widar_filename, widar_dir)

__all__ = [
    "CSIRecording", "clean_timestamps", "load_csi", "unwrap_counter", "list_variables", "load_variables",
    "SIGNFI_FILES", "SIGNFI_FS", "SignFiData", "load_signfi", "signfi_path", "to_canonical",
    "DFS_FREQS", "GESTURES", "WIDAR_FS", "find_widar_files", "load_widar_bvp", "load_widar_csi",
    "load_widar_dfs", "parse_widar_filename", "widar_dir",
]
