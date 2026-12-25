
function params = adaptive_default_params()
% ADAPTIVE_DEFAULT_PARAMS
% Default configuration for adaptive Moire removal.

% Spectral background estimation
params.backgroundWindow = 7;

% Robust threshold
params.alpha = 6;
params.minResidual = 0.8;

% Protect low-frequency image content
params.minFrequency = 0.015;

% Peak detection
params.maxPeaks = 8;
params.minPeakDistanceBins = 3;

% Adaptive notch width
params.widthFraction = 0.5;

params.minWidthBins = 0.75;
params.maxWidthBins = 6;

% Adaptive suppression
params.maxStrength = 0.98;

% Filter family
params.family = 'butterworth';
params.order = 2;

% Preserve padded spectrum DC
params.preserveDC = true;

end
