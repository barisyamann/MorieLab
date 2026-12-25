function config = restoration_default_config(algorithm)
if nargin < 1, algorithm = 'v1_fft'; end
params = advanced_moire_params();
if ismember(string(algorithm),["v3","v4","v5"]), params.maskType = 'elliptical'; end
if strcmp(algorithm,'v4'), params = local_filter_default_params(); end
if strcmp(algorithm,'v6'), params = adaptive_v6_default_params(); end
config = struct('algorithm',char(algorithm),'parameters',params,'colorMode','rgb', ...
    'blockSize',64,'overlap',0.5,'fusionMode','parallel','metricTolerance',1e-3);
if strcmp(algorithm,'v6')
    config.useStatisticalDetection = true;
    config.useSpectralReconstruction = true;
    config.useConservativeLocal = false;
    config.conservativeLocal = conservative_local_filter();
end
config.localOverrides = struct('useMultiScale',false,'useRadialBackground',false);
end
