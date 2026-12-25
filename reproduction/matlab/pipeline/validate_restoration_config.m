function config = validate_restoration_config(config)
config.algorithm = validatestring(config.algorithm,cellstr(list_restoration_algorithms()));
config.colorMode = validatestring(config.colorMode,{'rgb','ycbcr'});
config.fusionMode = validatestring(config.fusionMode,{'parallel','automatic','global','local','global-local','local-global'});
validateattributes(config.blockSize,{'numeric'},{'vector','integer','finite','>=',4,'nonempty'});
assert(all(2.^nextpow2(config.blockSize)==config.blockSize),'Block sizes must be powers of two.');
validateattributes(config.overlap,{'numeric'},{'scalar','finite','>',0,'<',1});
if strcmp(config.algorithm,'v6')
    defaults = restoration_default_config('v6');
    choices = {'useStatisticalDetection','useSpectralReconstruction','useConservativeLocal','conservativeLocal'};
    for k = 1:numel(choices)
        key = choices{k};
        if ~isfield(config,key), config.(key) = defaults.(key); end
        if k<4, validateattributes(config.(key),{'logical'},{'scalar'}); end
    end
    params = fieldnames(defaults.parameters);
    for k = 1:numel(params)
        key = params{k};
        if ~isfield(config.parameters,key), config.parameters.(key) = defaults.parameters.(key); end
    end
    validateattributes(config.parameters.statisticalWeight,{'numeric'},{'scalar','finite','>=',0,'<=',1});
    validateattributes(config.parameters.reconstructionStrength,{'numeric'},{'scalar','finite','>=',0,'<=',1});
    validateattributes(config.parameters.reconstructionRadius,{'numeric'},{'scalar','integer','positive','finite'});
    validateattributes(config.parameters.reconstructionSupport,{'numeric'},{'scalar','finite','>',0,'<=',1});
end
p = config.parameters;
validatestring(p.maskType,{'circular','elliptical','directional','region'});
validatestring(p.fftMethod,{'recursive','iterative','cached','vectorized'});
validatestring(p.channelFusion,{'independent','mean','maximum','consensus','confidence'});
validatestring(p.family,{'ideal','gaussian','butterworth'});
validatestring(p.scaleFusion,{'maximum','mean','weighted','confidence'});
validateattributes(p.scales,{'numeric'},{'vector','positive','odd','nonempty'});
validateattributes(p.backgroundWindow,{'numeric'},{'scalar','positive','odd'});
validateattributes(p.minWidthBins,{'numeric'},{'scalar','finite','positive'});
validateattributes(p.maxWidthBins,{'numeric'},{'scalar','finite','>=',p.minWidthBins});
validateattributes(p.maxStrength,{'numeric'},{'scalar','finite','>=',0,'<=',1});
validateattributes(p.maxPeaks,{'numeric'},{'scalar','integer','nonnegative','finite'});
validateattributes(p.alpha,{'numeric'},{'scalar','nonnegative','finite'});
validateattributes(p.minResidual,{'numeric'},{'scalar','nonnegative','finite'});
validateattributes(p.minFrequency,{'numeric'},{'scalar','nonnegative','finite','<=',sqrt(0.5)});
validateattributes(p.minPeakDistanceBins,{'numeric'},{'scalar','nonnegative','finite'});
validateattributes(p.widthFraction,{'numeric'},{'scalar','finite','>=',0,'<=',1});
validateattributes(p.order,{'numeric'},{'scalar','integer','positive','finite'});
validateattributes(config.metricTolerance,{'numeric'},{'scalar','nonnegative','finite'});
if isfield(config,'localOverrides')
    assert(all(ismember(fieldnames(config.localOverrides),fieldnames(p))), ...
        'Unknown local parameter override.');
end
end
