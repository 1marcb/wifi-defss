% Block G cross-check (textbook Section 12.6 MATLAB box): our MUSIC vs the
% Phased Array System Toolbox. Requires Phased Array System Toolbox.
%
% Export snapshots from Python first, e.g.:
%   from scipy.io import savemat
%   from wifi_sensing.sim.array_sim import ula_snapshots
%   X, _ = ula_snapshots([-20, 35], 3, 500, 20, np.random.default_rng(0))
%   savemat('music_snapshots.mat', {'X': X})

load('music_snapshots.mat', 'X');              % X is (M, T) in Python order
M = 3;  fc = 5.8e9;  c = physconst('LightSpeed');
array = phased.ULA('NumElements', M, 'ElementSpacing', c/fc/2);

est = phased.MUSICEstimator('SensorArray', array, ...
    'OperatingFrequency', fc, ...
    'NumSignalsSource', 'Property', 'NumSignals', 2, ...
    'DOAOutputPort', true, ...
    'SpatialSmoothing', 0);                     % set to 1 for the coherent-source case

[spec, doas] = est(X.');                        % MATLAB wants (T, M)
plot(est.ScanAngles, 10*log10(spec)); xlabel('angle (deg)'); ylabel('dB');
title(sprintf('Phased Array MUSIC: %s deg', mat2str(sort(doas), 3)));
% Expect peaks at -20 and 35 deg, matching wifi_sensing.array.music_spectrum.
% Sign convention: check whether the toolbox measures angle with the same
% sign as Equation (12.1); flip if the peaks come out mirrored.
