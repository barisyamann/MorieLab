function [R, details] = msf_crmd_restore(I, model, opts)
% MSF_CRMD_RESTORE Multi-Scale Spectral-Guided Classical Real Moire Denoiser (v2).
%
% Blind classical restoration for full-resolution real FHDMi RGB images.
% Uses MoireLab's Custom FFT (custom_fft2 / custom_ifft2) exclusively for
% all Fourier operations (zero built-in fft2/ifft2, no deep learning, no
% clean reference at inference time).
%
% Two cleanly separated operational modes:
%   opts.enable_photometric = false (default) -> MSF_CRMD_MoireOnly
%       Pure zero-DC spectral & luma-guided chroma moire suppression with
%       chroma-aware natural edge protection.
%   opts.enable_photometric = true            -> MSF_CRMD_Full
%       Stage 1 (MoireOnly) + Stage 2 (Per-image 39-feature Global RGB/Vignette
%       DC Ridge + 55-feature Multi-Scale Local Tone & Spatial Vignette Ridge).
%       With opts.photometric_model = 'tone' Stage 2 is instead the blind
%       per-image tone curve + vignette field (msf_crmd_tone_curve) and the
%       mode is reported as MSF_CRMD_Full_Tone.

tTotal = tic;
persistent toneCache tonePathCached

if nargin < 3 || isempty(opts)
    opts = msf_crmd_options();
end
if nargin < 2 || isempty(model)
    model = msf_crmd_load_model(opts.model_path);
end

if ischar(I) || (isstring(I) && isscalar(I))
    I = imread(I);
end
X = im2double(I);
validateattributes(X, {'double'}, {'real', 'finite', 'nonempty', '>=', 0, '<=', 1});
assert(ndims(X) == 3 && size(X, 3) == 3, ...
    'MoireLab:MSF_CRMD:InvalidInput', 'Expected an RGB image [H x W x 3].');

[H, W, ~] = size(X);
TILE = model.tile_size;
stride = model.stride;
fftMethod = char(opts.fft_method);
adaptive = isfield(opts, 'adaptive_wiener') && opts.adaptive_wiener;

% -------------------------------------------------------------------------
% Stage 1: Pure Zero-DC Cross-Channel Multi-Band Wiener WOLA (Custom FFT)
% -------------------------------------------------------------------------
ycc = rgb_to_ycbcr_bt601(X);
pad = stride;
yccPad = reflect_pad_3d(ycc, pad);
[Hp, Wp, ~] = size(yccPad);

% Symmetric 2D Hann analysis/synthesis window (exact match to np.hanning)
h1d = 0.5 - 0.5 * cos(2 * pi * (0:TILE-1)' / (TILE - 1));
win2d = h1d * h1d';

% Full 2D radial frequency grid matching custom_fft2 ordering
f1d = [0:(TILE/2 - 1), -(TILE/2):-1] / TILE;
[FX, FY] = meshgrid(f1d, f1d);
FR = hypot(FX, FY);

nBins = numel(model.bin_edges) - 1;
binIdx = cell(nBins, 1);
for b = 1:nBins
    mask = (FR >= model.bin_edges(b)) & (FR < model.bin_edges(b + 1));
    if b == 1
        mask(1, 1) = false; % Never touch DC
    end
    binIdx{b} = find(mask);
end

ys = 1:stride:(Hp - TILE + 1);
if isempty(ys) || ys(end) ~= (Hp - TILE + 1)
    ys = [ys, Hp - TILE + 1];
end
xs = 1:stride:(Wp - TILE + 1);
if isempty(xs) || xs(end) ~= (Wp - TILE + 1)
    xs = [xs, Wp - TILE + 1];
end

outPad = zeros(Hp, Wp, 3);
wSum = zeros(Hp, Wp);
w2sq = win2d .* win2d;

fourierTime = 0.0;
maxImagResidual = 0.0;
tileCount = 0;

startBin = model.wiener_start_bin + 1; % 0-based JSON index -> 1-based MATLAB
if adaptive
    activeBands = startBin:nBins;
    if model.use_chroma_bin1 && nBins >= 2, activeBands = union(2, activeBands); end
    analysis = @(r) analyze_row(yccPad, ys(r), xs, win2d, fftMethod, ...
        binIdx, activeBands, FX, FY);
    previousRow = [];
    currentRow = analysis(1);
    nextRow = [];
    if numel(ys) > 1, nextRow = analysis(2); end
    confidence = nan(numel(ys), numel(xs), nBins);
end

for iy = 1:numel(ys)
    y0 = ys(iy);
    y1 = y0 + TILE - 1;
    for ix = 1:numel(xs)
        x0 = xs(ix);
        x1 = x0 + TILE - 1;
        tileCount = tileCount + 1;

        if adaptive
            tile = currentRow(ix);
            [F1, F2, F3, pm, elapsed] = deal(tile.F1, tile.F2, tile.F3, tile.Mean, tile.FourierTime);
            strength = band_strength(currentRow, previousRow, nextRow, ix, activeBands, TILE);
            confidence(iy, ix, activeBands) = strength(activeBands);
        else
            patch = yccPad(y0:y1, x0:x1, :);
            [F1, F2, F3, pm, elapsed] = analyze_tile(patch, win2d, fftMethod);
            strength = ones(1, nBins);
        end
        fourierTime = fourierTime + elapsed;

        G1 = F1;
        G2 = F2;
        G3 = F3;

        % Optional chroma-only filtering on bin 2 (0-based bin 1: [0.005, 0.015) cyc/px)
        if model.use_chroma_bin1 && nBins >= 2
            idx = binIdx{2};
            if ~isempty(idx)
                Wb = squeeze(model.W_wiener(2, :, :));
                v1 = F1(idx); v2 = F2(idx); v3 = F3(idx);
                G2(idx) = Wb(2, 1) * v1 + Wb(2, 2) * v2 + Wb(2, 3) * v3;
                G3(idx) = Wb(3, 1) * v1 + Wb(3, 2) * v2 + Wb(3, 3) * v3;
                if adaptive
                    G2(idx) = v2 + strength(2) * (G2(idx) - v2);
                    G3(idx) = v3 + strength(2) * (G3(idx) - v3);
                end
            end
        end

        for b = startBin:nBins
            idx = binIdx{b};
            if isempty(idx), continue; end
            Wb = squeeze(model.W_wiener(b, :, :));
            v1 = F1(idx); v2 = F2(idx); v3 = F3(idx);
            G1(idx) = Wb(1, 1) * v1 + Wb(1, 2) * v2 + Wb(1, 3) * v3;
            G2(idx) = Wb(2, 1) * v1 + Wb(2, 2) * v2 + Wb(2, 3) * v3;
            G3(idx) = Wb(3, 1) * v1 + Wb(3, 2) * v2 + Wb(3, 3) * v3;
            if adaptive
                G1(idx) = v1 + strength(b) * (G1(idx) - v1);
                G2(idx) = v2 + strength(b) * (G2(idx) - v2);
                G3(idx) = v3 + strength(b) * (G3(idx) - v3);
            end
        end

        tF = tic;
        r1c = custom_ifft2(G1, fftMethod);
        r2c = custom_ifft2(G2, fftMethod);
        r3c = custom_ifft2(G3, fftMethod);
        fourierTime = fourierTime + toc(tF);

        maxImagResidual = max([maxImagResidual, ...
            max(abs(imag(r1c(:)))), max(abs(imag(r2c(:)))), max(abs(imag(r3c(:))))]);

        rec1 = real(r1c) + pm(1) * win2d;
        rec2 = real(r2c) + pm(2) * win2d;
        rec3 = real(r3c) + pm(3) * win2d;

        outPad(y0:y1, x0:x1, 1) = outPad(y0:y1, x0:x1, 1) + rec1 .* win2d;
        outPad(y0:y1, x0:x1, 2) = outPad(y0:y1, x0:x1, 2) + rec2 .* win2d;
        outPad(y0:y1, x0:x1, 3) = outPad(y0:y1, x0:x1, 3) + rec3 .* win2d;
        wSum(y0:y1, x0:x1) = wSum(y0:y1, x0:x1) + w2sq;
    end
    if adaptive && iy < numel(ys)
        previousRow = rmfield(currentRow, {'F1','F2','F3'});
        currentRow = nextRow;
        nextRow = [];
        if iy + 2 <= numel(ys), nextRow = analysis(iy + 2); end
    end
end

wCrop = max(wSum(pad+1:pad+H, pad+1:pad+W), 1e-12);
outYcc = outPad(pad+1:pad+H, pad+1:pad+W, :) ./ wCrop;

% Edge-preserving luma-guided chroma refinement
blend = model.chroma_guide_blend;
if blend > 0
    rG = model.chroma_guide_radius;
    eG = model.chroma_guide_eps;
    cbG = msf_crmd_guided_filter(outYcc(:, :, 1), outYcc(:, :, 2), rG, eG);
    crG = msf_crmd_guided_filter(outYcc(:, :, 1), outYcc(:, :, 3), rG, eG);
    outYcc(:, :, 2) = (1 - blend) * outYcc(:, :, 2) + blend * cbG;
    outYcc(:, :, 3) = (1 - blend) * outYcc(:, :, 3) + blend * crG;
end

% Chroma-aware natural luma-edge protection:
% Protects strong clean edges while enabling full Wiener suppression where
% local high-frequency chroma energy indicates LCD moire interference.
if model.edge_sigma > 0
    yIn = ycc(:, :, 1);
    gx = zeros(H, W);
    gy = zeros(H, W);
    gx(:, 2:W-1) = yIn(:, 3:W) - yIn(:, 1:W-2);
    gx(:, 1) = gx(:, 2);
    gx(:, W) = gx(:, W-1);
    gy(2:H-1, :) = yIn(3:H, :) - yIn(1:H-2, :);
    gy(1, :) = gy(2, :);
    gy(H, :) = gy(H-1, :);
    gradMag = hypot(gx, gy);
    edgeProtect = exp(-((gradMag / model.edge_sigma) .^ 2));

    cbHf = ycc(:, :, 2) - box_filter_2d(ycc(:, :, 2), 3);
    crHf = ycc(:, :, 3) - box_filter_2d(ycc(:, :, 3), 3);
    chEnv = box_filter_2d(hypot(cbHf, crHf), 6);
    moireProb = min(1.0, max(0.0, (chEnv - model.chroma_boost_thr) / max(model.chroma_boost_scale, 1e-6)));

    wApply = max(edgeProtect, moireProb);
    yRes = yIn - outYcc(:, :, 1);
    outYcc(:, :, 1) = yIn - wApply .* yRes;
end

% Enforce exact zero-DC invariance in YCbCr
for c = 1:3
    outYcc(:, :, c) = outYcc(:, :, c) - (mean(mean(outYcc(:, :, c))) - mean(mean(ycc(:, :, c))));
end

R_moire = ycbcr_to_rgb_bt601(outYcc);
stage1Time = toc(tTotal);

% -------------------------------------------------------------------------
% Stage 2 (Optional): Per-Image Global DC + Multi-Scale Local & Vignette
% -------------------------------------------------------------------------
photometric = 'dc';
if isfield(opts, 'photometric_model'), photometric = lower(char(opts.photometric_model)); end
if opts.enable_photometric && strcmp(photometric, 'tone')
    tonePath = '';
    if isfield(opts, 'tone_model_path'), tonePath = opts.tone_model_path; end
    if isempty(toneCache) || ~isequal(tonePathCached, tonePath)
        toneCache = msf_crmd_load_tone_model(tonePath);
        tonePathCached = tonePath;
    end
    R = msf_crmd_tone_curve(R_moire, X, toneCache);
    modeName = 'MSF_CRMD_Full_Tone';
elseif opts.enable_photometric
    assert(strcmp(photometric, 'dc'), 'MoireLab:MSF_CRMD:InvalidOptions', ...
        'photometric_model must be ''dc'' or ''tone''.');
    R = apply_global_local_vignette(R_moire, model);
    modeName = 'MSF_CRMD_Full';
else
    R = R_moire;
    modeName = 'MSF_CRMD_MoireOnly';
end

details = struct( ...
    'Mode', modeName, ...
    'Runtime', toc(tTotal), ...
    'Stage1Runtime', stage1Time, ...
    'FourierTime', fourierTime, ...
    'TileCount', tileCount, ...
    'ImaginaryResidual', maxImagResidual, ...
    'FFTMethod', fftMethod, ...
    'EnablePhotometric', logical(opts.enable_photometric), ...
    'MoireOnlyImage', R_moire ...
);
if adaptive, details.WienerConfidence = confidence; end
end

function [F1, F2, F3, pm, elapsed] = analyze_tile(patch, win, method)
pm = mean(mean(patch, 1), 2);
t = tic;
F1 = custom_fft2((patch(:,:,1) - pm(1)) .* win, method);
F2 = custom_fft2((patch(:,:,2) - pm(2)) .* win, method);
F3 = custom_fft2((patch(:,:,3) - pm(3)) .* win, method);
elapsed = toc(t);
end

function tiles = analyze_row(img, top, xs, win, method, bins, active, fx, fy)
n = size(win, 1);
tiles = repmat(struct('F1', [], 'F2', [], 'F3', [], 'Mean', [], ...
    'FourierTime', 0, 'Peak', [], 'Evidence', []), 1, numel(xs));
for col = 1:numel(xs)
    patch = img(top+(0:n-1), xs(col)+(0:n-1), :);
    [f1, f2, f3, meanRgb, elapsed] = analyze_tile(patch, win, method);
    peak = zeros(numel(bins), 2);
    evidence = zeros(1, numel(bins));
    chromaPower = abs(f2).^2 + abs(f3).^2;
    for b = active
        idx = bins{b};
        if isempty(idx), continue; end
        p = chromaPower(idx);
        [height, k] = max(p);
        j = idx(k);
        peak(b,:) = [fx(j), fy(j)];
        relativeHeight = height / max(mean(p), eps);
        fraction = height / max(sum(p), eps);
        amplitude = sqrt(height) / sum(win, 'all');
        chromaShare = height / max(height + abs(f1(j))^2, eps);
        evidence(b) = clamp01((log2(max(relativeHeight, 1)) - 3) / 4) ...
            * clamp01((fraction - .004) / .025) ...
            * clamp01((amplitude - .0005) / .0025) ...
            * (.4 + .6 * chromaShare);
    end
    tiles(col) = struct('F1', f1, 'F2', f2, 'F3', f3, 'Mean', meanRgb, ...
        'FourierTime', elapsed, 'Peak', peak, 'Evidence', evidence);
end
end

function strength = band_strength(row, previous, following, col, active, tileSize)
tile = row(col);
neighbors = row([max(1,col-1):col-1, col+1:min(numel(row),col+1)]);
neighbors = rmfield(neighbors, {'F1','F2','F3'});
if ~isempty(previous), neighbors(end+1) = previous(col); end
if ~isempty(following)
    neighbors(end+1) = rmfield(following(col), {'F1','F2','F3'});
end
strength = zeros(size(tile.Evidence));
for b = active
    support = 0;
    p = tile.Peak(b,:);
    for k = 1:numel(neighbors)
        q = neighbors(k).Peak(b,:);
        % Treat conjugate peaks as the same orientation and allow gradual drift.
        distance = min(norm(p-q), norm(p+q));
        tolerance = max(3 / tileSize, .12 * norm(p));
        support = max(support, clamp01(2 * neighbors(k).Evidence(b)) ...
            * clamp01(1 - distance / tolerance));
    end
    strength(b) = clamp01(1.8 * tile.Evidence(b) * (.55 + .45 * support));
end
end

function x = clamp01(x)
x = min(1, max(0, x));
end

function ycc = rgb_to_ycbcr_bt601(img)
r = img(:, :, 1);
g = img(:, :, 2);
b = img(:, :, 3);
ycc = zeros(size(img));
ycc(:, :, 1) =  0.299000 * r + 0.587000 * g + 0.114000 * b;
ycc(:, :, 2) = -0.168736 * r - 0.331264 * g + 0.500000 * b;
ycc(:, :, 3) =  0.500000 * r - 0.418688 * g - 0.081312 * b;
end

function rgb = ycbcr_to_rgb_bt601(ycc)
y  = ycc(:, :, 1);
cb = ycc(:, :, 2);
cr = ycc(:, :, 3);
rgb = zeros(size(ycc));
rgb(:, :, 1) = y + 1.402000 * cr;
rgb(:, :, 2) = y - 0.344136 * cb - 0.714136 * cr;
rgb(:, :, 3) = y + 1.772000 * cb;
rgb = min(1.0, max(0.0, rgb));
end

function out = reflect_pad_3d(A, pad)
[H, W, C] = size(A);
iy = reflect_indices(H, pad);
ix = reflect_indices(W, pad);
out = A(iy, ix, 1:C);
end

function idx = reflect_indices(N, pad)
raw = (1 - pad):(N + pad);
if N == 1
    idx = ones(size(raw));
    return;
end
period = 2 * (N - 1);
m = mod(raw - 1, period);
idx = min(m, period - m) + 1;
end

function out = box_filter_2d(img, r)
[H, W] = size(img);
r = max(0, round(r));
if r == 0
    out = img;
    return;
end
iy = [ones(1, r), 1:H, repmat(H, 1, r)];
ix = [ones(1, r), 1:W, repmat(W, 1, r)];
padded = img(iy, ix);
S = zeros(H + 2*r + 1, W + 2*r + 1);
S(2:end, 2:end) = cumsum(cumsum(padded, 1), 2);
win = 2*r + 1;
out = (S(win+1:end, win+1:end) - S(1:end-win, win+1:end) ...
     - S(win+1:end, 1:end-win) + S(1:end-win, 1:end-win)) / (win * win);
end

function out = apply_global_local_vignette(img, model)
% Stage 2: Per-image 39-feature Global DC Ridge + 55-feature Multi-Scale
% Local Tone & Spatial Vignette Ridge on 8px coarse grid, bilinearly upsampled.
[h, w, ~] = size(img);
step = 8;
Hc = ceil(h / step);
Wc = ceil(w / step);

% 8x8 block average
P = img(min(1:step*Hc, h), min(1:step*Wc, w), :);
Z = reshape(mean(reshape(P, step, Hc, step, Wc, 3), [1 3]), Hc, Wc, 3);

% --- Global DC branch (39 features -> 79 with intercept + squared terms) ---
g = compute_global_features(img, Z);
gn = (g - model.global_mean) ./ model.global_std;
gnClip = min(3.0, max(-3.0, gn));
phiG = [1.0, gn, gnClip .* gnClip];
dc = min(0.22, max(-0.22, phiG * model.W_global)); % [1 x 3]

% --- Local Multi-Scale + Spatial Vignette branch (55 features) ---
F = compute_local_features(Z); % [Hc x Wc x 55]
F2d = reshape(F, Hc * Wc, size(F, 3));
locC = reshape(min(0.18, max(-0.18, F2d * model.W_local)), Hc, Wc, 3);
locC = locC - mean(mean(locC, 1), 2);

% Bilinear upsampling of coarse block centers to full (h, w)
[ix, iy] = meshgrid( ...
    min(Wc, max(1, ((1:w) - 0.5) / step + 0.5)), ...
    min(Hc, max(1, ((1:h) - 0.5) / step + 0.5)));
locFull = zeros(h, w, 3);
if Hc >= 2 && Wc >= 2
    for c = 1:3
        locFull(:, :, c) = interp2(locC(:, :, c), ix, iy, 'linear');
    end
end
locFull = locFull - mean(mean(locFull, 1), 2);

out = min(1.0, max(0.0, img + reshape(dc, 1, 1, 3) + locFull));
end

function g = compute_global_features(X, Z)
[Hc, Wc, ~] = size(Z);
Zflat = reshape(Z, Hc * Wc, 3);
levels = [0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98];
S = sort(Zflat, 1);
n = size(S, 1);
idx = 1 + levels(:) * (n - 1);
lo = floor(idx);
hi = ceil(idx);
frac = idx - lo;
pcts = S(lo, :) .* (1 - frac) + S(hi, :) .* frac; % [7 x 3]
pctVec = reshape(pcts, 1, 21); % channel-major matching Python .T.ravel()

mu = mean(Zflat, 1);
sd = std(Zflat, 1, 1); % population std matching numpy .std()

chroma = max(Z, [], 3) - min(Z, [], 3);
cFlat = sort(chroma(:));
cIdx = 1 + 0.90 * (numel(cFlat) - 1);
cLo = floor(cIdx); cHi = ceil(cIdx);
c90 = cFlat(cLo) * (1 - (cIdx - cLo)) + cFlat(cHi) * (cIdx - cLo);
cStats = [mean(cFlat), std(cFlat, 1), c90];

dark = squeeze(mean(mean(X < 0.02, 1), 2))';
bright = squeeze(mean(mean(X > 0.98, 1), 2))';

cy0 = max(1, round(0.25 * Hc) + 1); cy1 = min(Hc, round(0.75 * Hc));
cx0 = max(1, round(0.25 * Wc) + 1); cx1 = min(Wc, round(0.75 * Wc));
centerMu = squeeze(mean(mean(Z(cy0:cy1, cx0:cx1, :), 1), 2))';
vig = centerMu - mu;

g = [pctVec, mu, sd, cStats, dark, bright, vig]; % [1 x 39]
end

function F = compute_local_features(Z)
[Hc, Wc, ~] = size(Z);
mu = mean(mean(Z, 1), 2);
y = 0.299 * Z(:, :, 1) + 0.587 * Z(:, :, 2) + 0.114 * Z(:, :, 3);
clr = Z - y;

s1 = zeros(Hc, Wc, 3);
s2 = zeros(Hc, Wc, 3);
s3 = zeros(Hc, Wc, 3);
for c = 1:3
    s1(:, :, c) = box_filter_2d(Z(:, :, c), 2);
    s2(:, :, c) = box_filter_2d(Z(:, :, c), 8);
    s3(:, :, c) = box_filter_2d(Z(:, :, c), 24);
end

[xx, yy] = meshgrid(linspace(-1, 1, Wc), linspace(-1, 1, Hc));
r2 = xx .* xx + yy .* yy;
r4 = r2 .* r2;

F = cat(3, ...
    Z, Z.^2, Z.^3, clr, abs(clr), ...
    Z - s1, s1 - s2, s2 - s3, Z - s3, s3, ...
    (Z - s3) .* y, (Z - s3) .* (1 - y), ...
    clr .* y, clr .* mu, Z .* mu, ...
    r2, r4, xx, yy, ...
    Z .* r2, (Z - mu) .* r2); % [Hc x Wc x 55]

F = F - mean(mean(F, 1), 2);
end
