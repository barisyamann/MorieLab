function [R,details] = local_adaptive_moire_filter(I,p,blockSize,overlap,blockProcessor,clipOutput)
% Stream windowed blocks through weighted overlap-add.
timer = tic;
if nargin < 2, p = local_filter_default_params(); end
if nargin < 3, blockSize = 64; end
if nargin < 4, overlap = 0.5; end
if nargin < 5 || isempty(blockProcessor), blockProcessor = @(block,window,~)advanced_moire_filter(block,p,window); end
if nargin < 6, clipOutput = true; end
[padded,layout] = pad_image_for_blocks(I,blockSize,overlap);
w = custom_hann_window2d(blockSize,blockSize);
w2 = w.^2;
accumulator = zeros(size(padded));
denominator = zeros(size(padded,[1 2]));
confidence = denominator;
count = size(layout.Coordinates,1);
blockPeaks = cell(count,1);
blockRegions = cell(count,1);
blockConfidence = zeros(count,1);
removedEnergy = zeros(count,1);
dominant = NaN(count,2);
totalPeaks = 0;
fourierTime = 0; detectionTime = 0; maskTime = 0; filteringTime = 0; reconstructionTime = 0;
imaginaryResidual = 0;
for k = 1:count
    rows = layout.Coordinates(k,1)+(0:blockSize-1);
    cols = layout.Coordinates(k,2)+(0:blockSize-1);
    [block,d] = blockProcessor(padded(rows,cols,:),w,layout.Coordinates(k,:)-[layout.Padding(1),layout.Padding(3)]);
    t = tic;
    accumulator(rows,cols,:) = accumulator(rows,cols,:)+w.*block;
    denominator(rows,cols) = denominator(rows,cols)+w2;
    confidence(rows,cols) = confidence(rows,cols)+w2*d.Confidence;
    blockPeaks{k} = d.DetectedPeaks;
    blockRegions{k} = d.Regions;
    blockConfidence(k) = d.Confidence;
    if ~clipOutput
        energy = sum(abs(d.OriginalSpectrum).^2,'all');
        removedEnergy(k) = sum(abs(d.OriginalSpectrum-d.FilteredSpectrum).^2,'all')/max(energy,eps);
    end
    for c = 1:numel(d.DetectedPeaks)
        peaks = d.DetectedPeaks{c};
        if isempty(peaks), continue; end
        [value,idx] = max([peaks.Confidence]);
        if isnan(dominant(k,1)) || value >= d.Confidence
            dominant(k,:) = [peaks(idx).FrequencyX,peaks(idx).FrequencyY];
        end
    end
    totalPeaks = totalPeaks+sum(d.PeakCount);
    fourierTime = fourierTime+d.FourierTime;
    detectionTime = detectionTime+d.DetectionTime;
    maskTime = maskTime+d.MaskGenerationTime;
    filteringTime = filteringTime+d.FilteringTime;
    reconstructionTime = reconstructionTime+d.ReconstructionTime+toc(t);
    imaginaryResidual = max(imaginaryResidual,d.ImaginaryResidual);
end
t = tic;
raw = reconstruct_overlap_add(accumulator,denominator,layout);
details.ConfidenceMap = reconstruct_overlap_add(confidence,denominator,layout);
details.ReconstructionWeights = denominator(layout.Rows,layout.Columns);
details.ClippingRatio = mean(raw(:)<0 | raw(:)>1);
R = raw;
if clipOutput, R = min(max(raw,0),1); end
if totalPeaks == 0
    R = I;
    details.ClippingRatio = 0;
end
details.Layout = layout;
details.BlockPeaks = blockPeaks;
details.BlockRegions = blockRegions;
details.BlockConfidence = blockConfidence;
if ~clipOutput, details.RemovedEnergyRatio = removedEnergy; end
details.DominantFrequencies = dominant;
details.PeakCount = totalPeaks;
details.FourierTime = fourierTime;
details.DetectionTime = detectionTime;
details.MaskGenerationTime = maskTime;
details.FilteringTime = filteringTime;
details.ReconstructionTime = reconstructionTime+toc(t);
details.ImaginaryResidual = imaginaryResidual;
details.ExecutionTime = toc(timer);
end
