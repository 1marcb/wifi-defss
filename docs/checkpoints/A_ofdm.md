# Checkpoint A -- OFDM and the origin of CSI

**Status: passed (simulation).** Notebook: `notebooks/checkpoint_A_ofdm.ipynb`

![recovered vs true channel](../../results/figures/block_a_ofdm/step_1_4-1_5.png)

- The least-squares estimate H_hat[k] = Y[k]/X[k] lands on FFT(h): its error variance is
  **1.15x the predicted noise floor** at 30 dB (1.0 = exactly at the floor), and the
  error falls at -0.99 dB per dB of SNR (theory -1.00).
- Null subcarriers (DC, guards) return NaN rather than inf, so nothing downstream is poisoned.
- Removing the cyclic prefix drops the EVM from -29.1 dB to **-10.7 dB**; a tap beyond the
  prefix gives -13.2 dB. Same mechanism: the convolution is no longer circular.
- A two-tap channel with delay D produces exactly D nulls across the 64 bins -- delay
  spread made visible in the frequency domain.

**Correction found.** The book's first test (Listing 6.2) asserts `allclose(rtol=0.05)`
over all 64 bins. With a 16-QAM preamble, inner points (|X|^2 = 0.2) amplify the LS noise
2.2x, so on a faded bin the relative error's std is itself ~5 %: the assertion passes for
only ~29 % of random seeds. The test suite asserts the median error and the exact noise
floor instead.

**Be able to say:** the cyclic prefix makes linear convolution look circular, and the DFT
diagonalises circular convolution -- which is why CSI is one complex division per subcarrier.
