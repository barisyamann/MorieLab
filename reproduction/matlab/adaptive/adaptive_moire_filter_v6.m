function [R,d] = adaptive_moire_filter_v6(I,config)
% Blind global V6 restoration with independently selectable components.
timer = tic;
p = config.parameters;
p.preserveDC = true;
t = tic;
F = custom_fftshift2(custom_image_fft(I,p.fftMethod));
d.FourierTime = toc(t);
[M,N,C] = size(F);
H = ones(M,N,C);
analysis = cell(C,1);
peaks = analysis;
background = analysis;
d.DetectionTime = 0;
d.FilteringTime = 0;
for c = 1:C
    if c>1 && isequal(I(:,:,c),I(:,:,1))
        peaks{c} = peaks{1};
        analysis{c} = analysis{1};
        H(:,:,c) = H(:,:,1);
        background{c} = background{1};
        continue
    end
    t = tic;
    if config.useStatisticalDetection
        [peaks{c},analysis{c}] = detect_statistical_moire_peaks(F(:,:,c),p,p.statisticalWeight);
    else
        [peaks{c},analysis{c}] = detect_moire_peaks(F(:,:,c),p,@estimate_spectral_background_optimized);
    end
    d.DetectionTime = d.DetectionTime+toc(t);
    t = tic;
    mask = create_adaptive_notch_mask(M,N,peaks{c},p);
    if config.useSpectralReconstruction && any(mask(:)<1)
        depth = 1-mask;
        suspect = depth>=p.reconstructionSupport;
        w = p.reconstructionStrength*depth/max(max(depth,[],'all'),eps);
        [~,background{c},mask] = apply_spectral_reconstruction(F(:,:,c),w,suspect,p.reconstructionRadius);
    end
    H(:,:,c) = mask;
    d.FilteringTime = d.FilteringTime+toc(t);
end
d.OriginalSpectrum = F;
d.FilteredSpectrum = F.*H;
d.Mask = H;
d.DetectedPeaks = peaks;
d.Analysis = analysis;
d.PeakCount = cellfun(@numel,peaks);
d.ImaginaryResidual = 0;
d.ReconstructionTime = 0;
d.FallbackReason = "";
raw = I;
if any(H(:)~=1)
    [raw,result] = apply_filter_to_spectrum(F,H,size(I),p.fftMethod,false);
    d.ReconstructionTime = result.ReconstructionTime;
    d.ImaginaryResidual = result.ImaginaryResidual;
else
    d.FallbackReason = "global_identity";
end
if config.useStatisticalDetection
    d.NaturalSpectrum = cellfun(@(a)a.NaturalSpectrum,analysis,UniformOutput=false);
    d.StatisticalResidual = cellfun(@(a)a.StatisticalResidual,analysis,UniformOutput=false);
    d.CombinedDetectionScore = cellfun(@(a)a.CombinedDetectionScore,analysis,UniformOutput=false);
end
if config.useSpectralReconstruction
    d.EstimatedBackgroundMagnitude = background;
    d.ReconstructedSpectrum = d.FilteredSpectrum;
end
if config.useConservativeLocal
    [raw,loc] = conservative_local_filter(raw,config.conservativeLocal,peaks,false);
    d.LocalConfidenceMap = loc.ConfidenceMap;
    d.ConfidenceMap = loc.ConfidenceMap;
    d.Local = loc;
    d.GlobalPeakCount = d.PeakCount;
    d.PeakCount = sum(d.PeakCount)+loc.PeakCount;
    d.FourierTime = d.FourierTime+loc.FourierTime;
    d.ImaginaryResidual = max(d.ImaginaryResidual,loc.ImaginaryResidual);
end
d.ClippingRatio = mean(raw(:)<0 | raw(:)>1);
R = min(max(raw,0),1);
d.AppliedCorrection = I-R;
d.ExecutionTime = toc(timer);
end
