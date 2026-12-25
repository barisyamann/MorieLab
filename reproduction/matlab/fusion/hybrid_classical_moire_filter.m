function [R,d] = hybrid_classical_moire_filter(I,config)
p = config.parameters;
localParams = p;
if isfield(config,'localOverrides')
    fields = fieldnames(config.localOverrides);
    for k = 1:numel(fields)
        localParams.(fields{k}) = config.localOverrides.(fields{k});
    end
end
mode = config.fusionMode;
if strcmp(mode,'global')
    [R,d] = advanced_moire_filter(I,p);
    d.Strategy = mode;
    return
elseif strcmp(mode,'local')
    [R,d] = multiscale_local_filter(I,localParams,config.blockSize,config.overlap);
    d.Strategy = mode;
    return
end
if strcmp(mode,'local-global')
    [L,ld] = multiscale_local_filter(I,localParams,config.blockSize,config.overlap);
    [G,gd] = advanced_moire_filter(L,p);
else
    [G,gd] = advanced_moire_filter(I,p);
    localInput = I;
    if strcmp(mode,'global-local'), localInput = G; end
    [L,ld] = multiscale_local_filter(localInput,localParams,config.blockSize,config.overlap);
end
d = gd;
d.Global = gd;
d.Local = ld;
d.SpatialVariation = local_variation(ld);
d.Strategy = mode;
switch mode
    case 'global-local'
        R = L;
    case 'local-global'
        R = G;
    case 'automatic'
        if gd.Confidence > 0 && d.SpatialVariation < 1/max(config.blockSize) && ...
                gd.Confidence >= mean(ld.ConfidenceMap(:))
            R = G;
            d.Strategy = 'global';
        else
            R = L;
            d.Strategy = 'local';
        end
    otherwise
        [R,d.FusionWeightMap] = fuse_global_local_results(G,L,gd.Confidence,ld.ConfidenceMap);
end
d.ConfidenceMap = max(gd.Confidence,ld.ConfidenceMap);
d.PeakCount = sum(gd.PeakCount)+sum(ld.PeakCount);
d.ImaginaryResidual = max(gd.ImaginaryResidual,ld.ImaginaryResidual);
d.ClippingRatio = NaN; % Branch clipping counts do not describe the fused image.
for field = ["FourierTime","DetectionTime","FilteringTime","MaskGenerationTime","ReconstructionTime"]
    d.(field) = gd.(field)+ld.(field);
end
end

function variation = local_variation(d)
if isfield(d,'Scales')
    variation = mean(cellfun(@local_variation,d.Scales));
else
    variation = compute_spatial_variation_score(d.DominantFrequencies);
end
end
