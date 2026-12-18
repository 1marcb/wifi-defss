## Block E -- real data (SignFi + Widar3.0 20181128)

| Check | Result |
|---|---|
| SignFi loaded | [5520, 200, 30, 3] from `csid_lab`, 276 classes |
| Coherence: adjacent-packet / adjacent-subcarrier abs(CSI) correlation, SignFi as stored | 0.220 / 0.228 -- **not a physical channel** |
| Same check, Widar3.0 raw Intel 5300 (io/intel5300.py) | 0.770 / 0.807 -- physical |
| Widar raw phase slope spread, 20 packets | 0.030 rad/subcarrier (the scribble, Eq. 8.3) |
| Packet timing (Step 1.26), 60 Widar captures | median 1.000 ms, 5-95 % 0.899-1.125 ms, max 6.9 ms; 6.5 % of intervals off by >20 % |
| Chain run unchanged: SignFi instances / failures | 50 / 0 |
| Chain run unchanged: Widar recordings (true timestamps) / failures | 50 / 0 |
| Checkpoint E | **PASSED** |

SignFi's values are reproduced byte-for-byte by the loader (checked against a raw MAT-v5
decode), so the incoherence is in the stored data; the values cluster near multiples of 32
in units of half the per-packet scale, consistent with a bit-misaligned unpacking upstream
(unconfirmed). Classification on SignFi still works (a fixed distortion is learnable), but
MUSIC/SpotFi on real data use Widar3.0's raw captures.
