function [out, info] = msf_crmd_tone_curve(img, src, tm)
% MSF_CRMD_TONE_CURVE Blind per-image tone curve + vignette field (MSF_CRMD Stage 2, 'tone').
%
%   out = msf_crmd_tone_curve(img, src, tm)
%   img : RGB image to correct (normally the Stage 1 MoireOnly output), [0,1]
%   src : original input used for the global features (normally the raw input)
%   tm  : struct from jsondecode(tone_curve_model.json) (see msf_crmd_load_tone_model)
%
% Per channel c:  out_c = sum_k hat_k(img_c) theta_ck + sum_{c'~=c} img_c' beta
%                       + sum_j s_j(u,v) (a_j + g_j img_c) + d0 + d1 img_c + d2 img_c^2
% where every coefficient is W_c * phi(src). Fitted in Python on the FHDMi train subset
% (python/classical/fit_tone_curve.py). No reference image and no FFT are used.

if nargin < 2 || isempty(src), src = img; end
f = tone_global_features(src, tm);
z = min(4, max(-4, (f - tm.feature_mean(:)') ./ tm.feature_std(:)'));
if tm.quad
    phi = [1, z, z .* z - 1]';
else
    phi = [1, z]';
end
[h, w, ~] = size(img);
S = tone_spatial_bases(h, w);
knots = tm.knots(:)';
out = zeros(h, w, 3);
coefs = zeros(numel(tm.W{1}) / numel(phi), 3);
for c = 1:3
    Wc = tm.W{c};
    coef = Wc * phi;          % [28 x 1]
    coefs(:, c) = coef;
    x = img(:, :, c);
    others = setdiff(1:3, c);
    acc = tone_hat_apply(x, knots, coef(1:13));
    acc = acc + coef(14) * img(:, :, others(1)) + coef(15) * img(:, :, others(2));
    for j = 1:5
        acc = acc + S(:, :, j) .* (coef(15 + j) + coef(20 + j) * x);
    end
    acc = acc + coef(26) + coef(27) * x + coef(28) * x .* x;
    out(:, :, c) = acc;
end
out = min(1, max(0, out));
info = struct('Features', f, 'Coefficients', coefs);
end

function y = tone_hat_apply(x, knots, theta)
x = min(1, max(0, x));
K = numel(knots);
k = discretize(x, knots);          % bin index 1..K-1 (x==1 -> K-1)
k(isnan(k)) = K - 1;
t = (x - knots(k)) ./ (knots(k + 1) - knots(k));
theta = theta(:)';
y = (1 - t) .* theta(k) + t .* theta(k + 1);
end

function S = tone_spatial_bases(h, w)
u = ((0:w-1) + 0.5) / w * 2 - 1;
v = ((0:h-1)' + 0.5) / h * 2 - 1;
[U, V] = meshgrid(u, v);
S = cat(3, U, V, U .* U - 1/3, V .* V - 1/3, U .* V);
end

function g = tone_global_features(X, tm)
step = tm.step;
[h, w, ~] = size(X);
Hc = ceil(h / step); Wc = ceil(w / step);
P = X(min(1:step*Hc, h), min(1:step*Wc, w), :);
Z = reshape(mean(reshape(P, step, Hc, step, Wc, 3), [1 3]), Hc, Wc, 3);
Zf = reshape(Z, [], 3);
pct = lin_quantile(Zf, tm.levels(:));           % [7 x 3]
mu = mean(Zf, 1);
sd = std(Zf, 1, 1);
chroma = max(Z, [], 3) - min(Z, [], 3);
cf = chroma(:);
cst = [mean(cf), std(cf, 1), lin_quantile(cf, 0.9)];
dark = squeeze(mean(mean(X < 0.02, 1), 2))';
bright = squeeze(mean(mean(X > 0.98, 1), 2))';
y = 0.299 * Z(:, :, 1) + 0.587 * Z(:, :, 2) + 0.114 * Z(:, :, 3);
ry = split3(Hc); rx = split3(Wc);
reg = zeros(1, 9); n = 0;
for a = 1:3
    for b = 1:3
        n = n + 1;
        blk = y(ry{a}, rx{b});
        reg(n) = mean(blk(:));
    end
end
reg = reg - mean(y(:));
g = [reshape(pct, 1, []), mu, sd, cst, dark, bright, reg];
end

function q = lin_quantile(V, levels)
S = sort(V, 1);
n = size(S, 1);
idx = levels(:) * (n - 1) + 1;
lo = floor(idx); hi = ceil(idx); f = idx - lo;
q = S(lo, :) .* (1 - f) + S(hi, :) .* f;
end

function parts = split3(n)
% numpy.array_split(arange(n), 3)
base = floor(n / 3); extra = mod(n, 3);
sizes = base * ones(1, 3); sizes(1:extra) = sizes(1:extra) + 1;
e = cumsum(sizes); s = e - sizes + 1;
parts = {s(1):e(1), s(2):e(2), s(3):e(3)};
end
