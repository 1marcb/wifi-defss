% Block A cross-check (textbook Section 6.6 MATLAB box): validate the hand-built
% OFDM chain against a standards-compliant 802.11n packet. Requires WLAN Toolbox.
%
% Note: H has 56 entries (active HT20 tones only). The NumPy simulator returns
% 64 FFT bins -- mask the nulls (wifi_sensing.constants.active_mask('ht20'))
% before comparing.

cfg = wlanHTConfig('ChannelBandwidth', 'CBW20', 'NumTransmitAntennas', 1);
txPSDU = randi([0 1], 8*100, 1);
tx = wlanWaveformGenerator(txPSDU, cfg);

tgn = wlanTGnChannel('SampleRate', 20e6, 'DelayProfile', 'Model-B');
rx = awgn(tgn(tx), 30, 'measured');

ind = wlanFieldIndices(cfg);
htltf = rx(ind.HTLTF(1):ind.HTLTF(2), :);
htltfDemod = wlanHTLTFDemodulate(htltf, cfg);
H = wlanHTLTFChannelEstimate(htltfDemod, cfg);     % 56 x 1 x 1

figure;
subplot(2,1,1); plot(20*log10(abs(H(:)))); ylabel('|H| (dB)'); title('WLAN Toolbox HT-LTF estimate');
subplot(2,1,2); plot(unwrap(angle(H(:)))); ylabel('phase (rad)'); xlabel('active tone');
save('wlan_htltf_estimate.mat', 'H');
