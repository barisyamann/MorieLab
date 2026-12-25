function params = advanced_moire_params(base)
if nargin < 1, base = adaptive_default_params(); end
params = base;
params.useRadialBackground = true;
params.useMultiScale = true;
params.scales = [3 7 15];
params.scaleFusion = 'maximum';
params.useHannWindow = false;
params.useSubpixel = true;
params.useConfidenceScoring = true;
params.maskType = 'circular';
params.channelFusion = 'independent';
params.fftMethod = 'vectorized';
params.useRegions = true;
end
