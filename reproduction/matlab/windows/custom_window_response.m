function [response,widthBins] = custom_window_response(w)
% Width between half-amplitude crossings for an oversampled window transform.
n = numel(w);
window = zeros(2^nextpow2(16*n),1);
window(1:n) = w(:);
response = abs(custom_fft_vectorized(window));
response = response/max(response);
edge = find(response<=0.5,1);
widthBins = NaN;
if ~isempty(edge), widthBins = 2*(edge-1)*n/numel(window); end
end
