function [methods,ablations,localGrid] = classical_experiment_methods(best)
% Construct fixed comparison and one-feature ablation configurations.
if nargin<1, best = []; end
methods = struct('Name',{},'Config',{},'Category',{});
for version = list_restoration_algorithms()
    if version=="v1_optimized" && isempty(best), continue; end
    c = restoration_default_config(version);
    if any(version==["v1_optimized","v1_fft"]) && ~isempty(best)
        c.parameters = advanced_moire_params(best);
    end
    methods(end+1) = entry(version,c,"blind");
end
for family = ["ideal","gaussian","butterworth"]
    c = restoration_default_config('corrupted');
    c.parameters.family = char(family);
    methods(end+1) = entry("oracle_"+family,c,"oracle");
end
c = restoration_default_config('v3');
c.colorMode = 'ycbcr';
methods(end+1) = entry("v3_ycbcr",c,"blind");
c.colorMode = 'rgb';
for method = ["mean","maximum","consensus","confidence"]
    c.parameters.channelFusion = char(method);
    methods(end+1) = entry("v3_joint_"+method,c,"blind");
end
c = restoration_default_config('v5');
for mode = ["global-local","local-global","automatic"]
    c.fusionMode = char(mode);
    methods(end+1) = entry("v5_"+mode,c,"blind");
end

c = restoration_default_config('v3');
ablations = entry("reference_v3",c,"blind");
for field = ["useRadialBackground","useMultiScale","useSubpixel","useConfidenceScoring"]
    altered = c;
    altered.parameters.(field) = false;
    ablations(end+1) = entry("without_"+field,altered,"blind");
end
altered = c;
altered.parameters.useHannWindow = true;
ablations(end+1) = entry("with_Hann",altered,"blind");
altered = c;
altered.parameters.maskType = 'circular';
ablations(end+1) = entry("circular_mask",altered,"blind");
altered = c;
altered.parameters.maskType = 'directional';
ablations(end+1) = entry("directional_mask",altered,"blind");
altered = c;
altered.parameters.maskType = 'region';
ablations(end+1) = entry("region_soft_mask",altered,"blind");
altered = c;
altered.parameters.useRegions = false;
ablations(end+1) = entry("point_support",altered,"blind");
altered = c;
altered.parameters.fftMethod = 'iterative';
ablations(end+1) = entry("without_fft_optimization",altered,"blind");
altered = c;
altered.colorMode = 'ycbcr';
ablations(end+1) = entry("ycbcr",altered,"blind");
altered = c;
altered.parameters.channelFusion = 'confidence';
ablations(end+1) = entry("joint_rgb",altered,"blind");
altered = c;
for scaleFusion = ["mean","weighted","confidence"]
    altered.parameters.scaleFusion = char(scaleFusion);
    ablations(end+1) = entry("scale_"+scaleFusion,altered,"blind");
end
c = restoration_default_config('v5');
ablations(end+1) = entry("fusion_parallel",c,"blind");
c.fusionMode = 'local';
ablations(end+1) = entry("fusion_local_only",c,"blind");
c.fusionMode = 'global';
ablations(end+1) = entry("fusion_global_only",c,"blind");
c = restoration_default_config('v4');
localGrid = struct('Name',{},'Config',{},'Category',{});
for side = [32 64 128]
    for overlap = [0.25 0.5 0.75]
        c.blockSize = side;
        c.overlap = overlap;
        localGrid(end+1) = entry("local_"+side+"_"+100*overlap,c,"blind");
    end
end
c.blockSize = [32 64 128];
c.overlap = 0.5;
localGrid(end+1) = entry("local_multiscale",c,"blind");
end

function e = entry(name,config,category)
e = struct('Name',string(name),'Config',config,'Category',string(category));
end
