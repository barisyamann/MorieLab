function [R,d] = advanced_moire_filter(I,p,localWindow)
% Shared global and local detector. A local window invokes unclipped synthesis.
timer = tic;
if nargin < 3, localWindow = []; end
local = ~isempty(localWindow);
g = I;
if local
    baseline = sum(I.*localWindow,[1 2])/sum(localWindow(:));
    g = (I-baseline).*localWindow;
end
t = tic;
[channels,representatives] = equivalent_channels(I);
uniqueF = custom_fftshift2(custom_image_fft(g(:,:,channels),p.fftMethod));
F = uniqueF(:,:,representatives);
d.FourierTime = toc(t);
[M,N,C] = size(F);
t = tic;
detectionF = F;
if p.useHannWindow && ~local
    window = custom_hann_window2d(size(I,1),size(I,2));
    I = I-sum(I.*window,[1 2])/sum(window(:));
    uniqueF = custom_fftshift2(custom_image_fft(I(:,:,channels).*window,p.fftMethod))/mean(window(:));
    detectionF = uniqueF(:,:,representatives);
end
d.FourierTime = d.FourierTime+toc(t);
t = tic;
analysis = cell(C,1);
peaks = analysis;
regions = analysis;
for c = channels
    analysis{c} = analyze_moire_spectrum(detectionF(:,:,c),p);
end
analysis = analysis(channels(representatives));
joint = C>1 && ~strcmp(p.channelFusion,'independent');
common = [];
if joint
    scores = cellfun(@(a)a.Score,analysis,'UniformOutput',false);
    common = fuse_channel_residuals(cat(3,scores{:}),p.channelFusion);
end
for c = channels
    if joint
        a = analysis{c};
        % Shared salience can propose a peak, but the channel must support attenuation.
        support = a.Residual>p.minResidual & a.Score>0.5*p.alpha;
        [peaks{c},analysis{c}] = detect_moire_peaks_v2(detectionF(:,:,c),p,a,common,support);
    elseif local && isfield(p,'guideFrequencies') && ~isempty(p.guideFrequencies)
        a = analysis{c};
        [~,~,fx,fy] = custom_frequency_grid(M,N);
        nearby = false(M,N);
        for k = 1:size(p.guideFrequencies,1)
            f = p.guideFrequencies(k,:);
            positive = hypot(mod(fx-f(1)+0.5,1)-0.5,mod(fy-f(2)+0.5,1)-0.5);
            negative = hypot(mod(fx+f(1)+0.5,1)-0.5,mod(fy+f(2)+0.5,1)-0.5);
            nearby = nearby | min(positive,negative)<=1.5/min(M,N);
        end
        score = a.Score+0.2*p.alpha*(nearby & a.Score>0.8*p.alpha);
        [peaks{c},analysis{c}] = detect_moire_peaks_v2(detectionF(:,:,c),p,a,score);
    else
        [peaks{c},analysis{c}] = detect_moire_peaks_v2(detectionF(:,:,c),p,analysis{c});
    end
    if local && isfield(p,'fixedNotchBins')
        for k = 1:numel(peaks{c})
            peaks{c}(k).Width = p.fixedNotchBins/min(M,N);
            peaks{c}(k).WidthBins = p.fixedNotchBins;
        end
    end
    if ~strcmp(p.maskType,'circular')
        if p.useRegions
            regions{c} = detect_spectral_regions(analysis{c},peaks{c},p);
        else
            regions{c} = peaks{c};
            for k = 1:numel(peaks{c})
                regions{c}(k).SigmaX = peaks{c}(k).WidthBins;
                regions{c}(k).SigmaY = peaks{c}(k).WidthBins;
                regions{c}(k).Orientation = 0;
            end
        end
    end
end
peaks = peaks(channels(representatives));
analysis = analysis(channels(representatives));
regions = regions(channels(representatives));
d.DetectionTime = toc(t);
t = tic;
H = ones(M,N,C);
confidence = 0;
for c = channels
    if strcmp(p.maskType,'circular')
        H(:,:,c) = create_adaptive_notch_mask(M,N,peaks{c},p);
    else
        H(:,:,c) = create_elliptical_notch_mask(M,N,regions{c},p);
    end
    confidence = max([confidence,peaks{c}.Confidence]);
end
H = H(:,:,channels(representatives));
d.MaskGenerationTime = toc(t);
t = tic;
if all(H(:)==1)
    R = g;
    f = struct('FilteredSpectrum',F,'ImaginaryResidual',0,'ClippingRatio',0,'ReconstructionTime',0);
else
    [R,f] = apply_filter_to_spectrum(F(:,:,channels),H(:,:,channels),size(g),p.fftMethod,~local);
    if numel(channels)<C
        R = R(:,:,representatives);
        raw = f.RawReconstruction(:,:,representatives);
        f.ClippingRatio = mean(raw(:)<0 | raw(:)>1);
        f.FilteredSpectrum = f.FilteredSpectrum(:,:,representatives);
    end
end
if local, R = R+baseline.*localWindow; end
d.FilteringTime = max(0,toc(t)-f.ReconstructionTime);
d.ReconstructionTime = f.ReconstructionTime;
d.OriginalSpectrum = F; d.FilteredSpectrum = f.FilteredSpectrum;
d.Mask = H; d.DetectedPeaks = peaks; d.PeakCount = cellfun(@numel,peaks);
d.Analysis = analysis; d.Regions = regions;
d.Confidence = confidence;
d.ImaginaryResidual = f.ImaginaryResidual;
d.ClippingRatio = f.ClippingRatio;
d.ExecutionTime = toc(timer);
end

function [channels,groups] = equivalent_channels(I)
% RGB data originating from a grayscale sensor can have identical planes.
channels = 1;
groups = ones(1,size(I,3));
for c = 2:size(I,3)
    group = find(arrayfun(@(index)isequal(I(:,:,index),I(:,:,c)),channels),1);
    if isempty(group)
        channels(end+1) = c;
        group = numel(channels);
    end
    groups(c) = group;
end
end
