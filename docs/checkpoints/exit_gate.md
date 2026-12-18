# Phase 1 exit gate (Chapter 14)

Be honest: a half-passed gate becomes a Phase 3 you cannot debug.

## Checklist

| Checkpoint | Status | Evidence |
|---|---|---|
| A -- OFDM | ✅ passed | error at 1.15x noise floor; CP demo (`A_ofdm.md`) |
| B -- Geometry | ✅ passed | ellipses undrawn, period 0.973 zones (`B_geometry.md`) |
| C -- Sanitization | ✅ passed | RMS-vs-SNR table (`C_sanitize.md`) |
| D -- Conditioning | ✅ passed | four-panel figure (`D_conditioning.md`) |
| E -- Real data | ⏳ **pending SignFi** | loaders tested on synthetic v7/v7.3 files |
| F -- Classification | 🟡 simulation done | five-split table on simulated data; Widar3.0 pending |
| G -- MUSIC | 🟡 synthetic done | real three-antenna CSI pending SignFi |
| H -- SpotFi | 🟡 synthetic done | real Intel 5300 heatmap pending SignFi |

E is **required before any hardware phase**; G is required for Phase 5.

## Self-assessment (answer without notes; if you cannot, the block is not finished)

1. Why is CSI a vector rather than a scalar, and what does each element represent physically?
2. What exactly does the cyclic prefix do, and what happens without it?
3. A person stands 2 m from a link and is undetectable. Give two physical reasons.
4. Why can you not cancel clock impairments between two separate ESP32 boards?
5. Why does linear phase detrending destroy time-of-flight information?
6. Your activity classifier gets 97 % accuracy. What is the first thing you should suspect?
7. Why is half-wavelength the correct antenna spacing?
8. Why does MUSIC fail on multipath reflections, and what fixes it?
9. At 80 MHz, what is your range resolution, and what does that imply about imaging a person?

## The buy decision (Section 14.3) -- not yet

Buy nothing until E passes. Then, one phase at a time, starting with the Phase 2 kit.
For Phase 3 later, check what this laptop already has:

```powershell
Get-NetAdapter | Select-Object Name, InterfaceDescription
```

An Intel AX200/AX210/AX211 means FeitCSI at $0 (dual-boot Linux). Do not buy an Intel
5300 until Checkpoint G passes on real data.

## MATLAB (Section 14.4)

Check whether your university has a campus-wide MATLAB license including WLAN and Phased
Array toolboxes; if so, run `matlab/crosscheck_*.m`. If not, do not buy one -- note in
the write-up that the MATLAB cross-checks were not performed.
