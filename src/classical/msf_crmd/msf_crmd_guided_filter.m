function q = msf_crmd_guided_filter(guide, src, radius, epsVal)
% MSF_CRMD_GUIDED_FILTER O(N) integral-image Guided Image Filter (He et al.,
% TPAMI 2013) in pure MATLAB with replicate border padding.
%
% Inputs:
%   guide  - 2D double guidance image (e.g. luma channel Y)
%   src    - 2D double filtering input image (e.g. chroma Cb or Cr)
%   radius - positive integer window radius (window size = 2*radius + 1)
%   epsVal - regularization parameter (> 0)

guide = double(guide);
src = double(src);

meanI = box_filter_integral(guide, radius);
meanP = box_filter_integral(src, radius);
corrI = box_filter_integral(guide .* guide, radius);
corrIP = box_filter_integral(guide .* src, radius);

varI = corrI - meanI .* meanI;
covIP = corrIP - meanI .* meanP;

a = covIP ./ (varI + epsVal);
b = meanP - a .* meanI;

meanA = box_filter_integral(a, radius);
meanB = box_filter_integral(b, radius);

q = meanA .* guide + meanB;
end

function out = box_filter_integral(img, r)
[H, W] = size(img);
r = max(0, round(r));
if r == 0
    out = img;
    return;
end

% Edge-replicate padding without toolbox dependencies
iy = [ones(1, r), 1:H, repmat(H, 1, r)];
ix = [ones(1, r), 1:W, repmat(W, 1, r)];
padded = img(iy, ix);

% 2D integral image with zero top row and left column
S = zeros(H + 2*r + 1, W + 2*r + 1);
S(2:end, 2:end) = cumsum(cumsum(padded, 1), 2);

win = 2*r + 1;
out = (S(win+1:end, win+1:end) - S(1:end-win, win+1:end) ...
     - S(win+1:end, 1:end-win) + S(1:end-win, 1:end-win)) / (win * win);
end
