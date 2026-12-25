function [R,d] = multiscale_local_filter(I,p,sizes,overlap)
if isscalar(sizes)
    [R,d] = local_adaptive_moire_filter(I,p,sizes,overlap);
    return
end
accumulator = zeros(size(I));
weights = zeros(size(I,[1 2]));
scales = cell(numel(sizes),1);
sumFields = {'PeakCount','FourierTime','DetectionTime','MaskGenerationTime', ...
    'FilteringTime','ReconstructionTime','ExecutionTime'};
d = cell2struct(num2cell(zeros(numel(sumFields),1)),sumFields,1);
d.ImaginaryResidual = 0;
for k = 1:numel(sizes)
    [restored,info] = local_adaptive_moire_filter(I,p,sizes(k),overlap);
    accumulator = accumulator+info.ConfidenceMap.*(restored-I);
    weights = weights+info.ConfidenceMap;
    scales{k} = info;
    for j = 1:numel(sumFields)
        field = sumFields{j};
        d.(field) = d.(field)+info.(field);
    end
    d.ImaginaryResidual = max(d.ImaginaryResidual,info.ImaginaryResidual);
end
R = min(max(I+accumulator./max(weights,eps),0),1);
d.ConfidenceMap = weights/numel(sizes);
d.ClippingRatio = 0;
d.Scales = scales;
end
