function Z = normalize_spectral_residual(R,valid)
samples = R(valid);
Z = zeros(size(R));
if isempty(samples), return; end
center = median(samples);
sigma = 1.4826*median(abs(samples-center));
Z = (R-center)/max(sigma,0.05);
end
