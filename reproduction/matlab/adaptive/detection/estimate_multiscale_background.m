function [B,R,Z] = estimate_multiscale_background(L,valid,windows,method)
limit = 2*floor((min(size(L))-1)/2)+1;
windows = unique(min(windows,limit),'stable');
n = numel(windows);
B = zeros([size(L) n]);
Z = B;
for k = 1:n
    B(:,:,k) = estimate_spectral_background_optimized(L,windows(k));
    Z(:,:,k) = normalize_spectral_residual(L-B(:,:,k),valid);
end
switch method
    case 'maximum'
        [Z,scale] = max(Z,[],3);
        B = B((1:numel(L))' + (scale(:)-1)*numel(L));
        B = reshape(B,size(L));
    case 'mean'
        B = mean(B,3);
        Z = mean(Z,3);
    case 'weighted'
        weights = reshape((1:n)/sum(1:n),1,1,[]);
        B = sum(B.*weights,3);
        Z = sum(Z.*weights,3);
    case 'confidence'
        weights = max(Z,0)+eps;
        weights = weights./sum(weights,3);
        B = sum(B.*weights,3);
        Z = sum(Z.*weights,3);
    otherwise
        error('Unknown scale fusion: %s',method);
end
R = L-B;
end
