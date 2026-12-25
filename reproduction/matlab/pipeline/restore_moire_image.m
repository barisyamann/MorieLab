function [R,details] = restore_moire_image(I,config)
% Blind entry point. Input is a normalized image or an image path.
timer = tic;
if nargin < 2, config = restoration_default_config(); end
config = validate_restoration_config(config);
if ischar(I) || isstring(I), I = load_image(I); end
validateattributes(I,{'numeric'},{'real','finite','nonempty','>=',0,'<=',1});
assert(ndims(I)<=3 && ismember(size(I,3),[1 3]),'Expected grayscale or RGB.');
I = double(I);
working = I;
ycbcr = strcmp(config.colorMode,'ycbcr') && size(I,3)==3;
if ycbcr, working = custom_rgb2ycbcr(I); end
p = config.parameters;
switch config.algorithm
    case 'corrupted'
        R = working;
        d = struct();
    case {'v1','v1_optimized'}
        [R,d] = adaptive_moire_filter(working,p);
        d.DetectedPeaks = d.Peaks;
    case 'v1_fft'
        [R,d] = adaptive_moire_filter_optimized(working,p);
        d.DetectedPeaks = d.Peaks;
    case {'v2','v3'}
        [R,d] = advanced_moire_filter(working,p);
    case 'v4'
        [R,d] = multiscale_local_filter(working,p,config.blockSize,config.overlap);
    case 'v6'
        [R,d] = adaptive_moire_filter_v6(working,config);
    case 'v5'
        [R,d] = hybrid_classical_moire_filter(working,config);
end
if ycbcr
    if isequal(R,working)
        R = I;
    else
        raw = custom_ycbcr2rgb(R);
        d.ClippingRatio = mean(raw(:)<0 | raw(:)>1);
        R = min(max(raw,0),1);
    end
end
details = struct('RestoredImage',R,'OriginalSpectrum',[],'FilteredSpectrum',[], ...
    'Mask',[],'DetectedPeaks',[],'ConfidenceMap',[],'Runtime',NaN, ...
    'FourierTime',NaN,'DetectionTime',NaN,'FilteringTime',NaN, ...
    'MaskGenerationTime',NaN,'ReconstructionTime',NaN,'PeakCount',[], ...
    'ImaginaryResidual',NaN,'ClippingRatio',NaN,'Parameters',p);
fields = fieldnames(d);
for k = 1:numel(fields), details.(fields{k}) = d.(fields{k}); end
details.Runtime = toc(timer);
end
