function config = optimization_default_config(profile)
if nargin < 1, profile = 'full'; end
config.profile = validatestring(profile,{'quick','standard','full'});
config.datasetDir = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), ...
    'data','synthetic_v2','validation');
config.datasetID = 'synthetic_v2';
config.algorithmVersion = 'adaptive-v1-vectorized';
config.seed = 42;
config.checkpoint = '';
config.reuseAlpha = true;
config.constraints = struct('precision',0.90,'cleanSSIM',0.99,'degradationRate',5);
config.peakGrid = {
    'minResidual',[0.4 0.6 0.8 1 1.2];
    'minFrequency',[0.005 0.01 0.015 0.02 0.025];
    'maxPeaks',[4 8 12 16];
    'minPeakDistanceBins',[1 2 3 4]};
config.notchGrid = {
    'widthFraction',[0.3 0.4 0.5 0.6 0.7];
    'minWidthBins',[0.5 0.75 1 1.5 2];
    'maxWidthBins',[3 6 9];
    'maxStrength',[0.8 0.9 0.95 0.98 1]};
end
