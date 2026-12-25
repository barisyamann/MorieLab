function [peaks,A] = detect_statistical_moire_peaks(F,p,weight)
% Fuse normalized local and radial power-law residuals in a centered spectrum.
validateattributes(weight,{'numeric'},{'scalar','real','finite','>=',0,'<=',1});
[M,N] = size(F);
[~,~,~,~,radius] = custom_frequency_grid(M,N);
valid = radius>0 & radius>=p.minFrequency;
power = abs(F).^2;
[natural,model] = fit_natural_spectrum(power,radius);
% Use V1's log-magnitude and periodic local median.
q = p;
q.useRadialBackground = false;
q.useMultiScale = false;
A = analyze_moire_spectrum(F,q);
stat = zeros(M,N);
if model.FitAvailable
    stat(valid) = log(power(valid)+model.PowerFloor)-log(natural(valid)+model.PowerFloor);
end
stat = (stat+stat(conjugate_indices(M),conjugate_indices(N)))/2;
z = normalize_spectral_residual(stat,valid);
combined = A.Score;
if model.FitAvailable
    combined = weight*A.Score+(1-weight)*z;
end
eligible = A.Residual>p.minResidual;
if model.FitAvailable && weight<1
    eligible = eligible & stat>0;
end
[peaks,A] = detect_moire_peaks_v2(F,q,A,combined,eligible);
A.NaturalSpectrum = natural;
A.NaturalSpectrumModel = model;
A.StatisticalResidual = stat;
A.CombinedDetectionScore = combined;
end
