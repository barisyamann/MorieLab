function [R,d] = conservative_local_filter(I,options,globalPeaks,clipOutput)
% Confidence-weight the correction from the existing local WOLA engine.
if nargin==0
    R = struct('BlockSize',64,'Overlap',0.5,'Alpha',9,'BackgroundWindow',5, ...
        'MaximumWeight',0.5,'MinimumConfidence',0.55,'EnergyKnee',0.15, ...
        'UseNeighbors',true,'UseGlobalGuidance',true,'UseConfidence',true);
    return
end
if nargin < 2, options = conservative_local_filter(); end
if nargin < 3, globalPeaks = {}; end
if nargin < 4, clipOutput = true; end
validateattributes(options.MinimumConfidence,{'numeric'},{'scalar','finite','>=',0,'<',1});
validateattributes(options.MaximumWeight,{'numeric'},{'scalar','finite','>=',0,'<=',1});
validateattributes(options.EnergyKnee,{'numeric'},{'scalar','finite','positive'});
p = local_filter_default_params();
p.alpha = options.Alpha;
p.backgroundWindow = options.BackgroundWindow;
p.family = 'gaussian';
p.maxPeaks = 2;
p.maxWidthBins = 2;
p.maxStrength = 0.55;
p.minFrequency = max(p.minFrequency,2/options.BlockSize);
p.minResidual = 1;
p.maskType = 'circular';
p.guideFrequencies = zeros(0,2);
if options.UseGlobalGuidance
    for k = 1:numel(globalPeaks)
        a = globalPeaks{k};
        if isempty(a), continue; end
        if isfield(a,'Confidence'), a = a([a.Confidence]>=options.MinimumConfidence); end
        p.guideFrequencies = [p.guideFrequencies; [a.FrequencyX]' [a.FrequencyY]'];
    end
end
[local,d] = local_adaptive_moire_filter(I,p,options.BlockSize,options.Overlap,[],false);
layout = d.Layout;
q = max(0,(d.BlockConfidence-options.MinimumConfidence)/(1-options.MinimumConfidence));
q = q.*min(1,options.EnergyKnee./max(d.RemovedEnergyRatio,eps));
d.NeighborConfidence = [];
if options.UseNeighbors
    d.NeighborConfidence = compute_neighbor_frequency_confidence(d.DominantFrequencies, ...
        layout.Coordinates,layout.Step,1.5/options.BlockSize);
    q = q.*(0.5+0.5*d.NeighborConfidence);
end
w = custom_hann_window2d(options.BlockSize,options.BlockSize).^2;
H = layout.Coordinates(end,1)+options.BlockSize-1;
N = layout.Coordinates(end,2)+options.BlockSize-1;
accumulator = zeros(H,N);
for k = 1:numel(q)
    rows = layout.Coordinates(k,1)+(0:options.BlockSize-1);
    cols = layout.Coordinates(k,2)+(0:options.BlockSize-1);
    accumulator(rows,cols) = accumulator(rows,cols)+q(k)*w;
end
d.ConfidenceMap = min(1,max(0,options.MaximumWeight* ...
    accumulator(layout.Rows,layout.Columns)./d.ReconstructionWeights));
if ~options.UseConfidence, d.ConfidenceMap = ones(size(d.ConfidenceMap)); end
d.AppliedCorrection = d.ConfidenceMap.*(I-local);
R = I-d.AppliedCorrection;
d.ClippingRatio = mean(R(:)<0 | R(:)>1);
if clipOutput, R = min(max(R,0),1); end
end
