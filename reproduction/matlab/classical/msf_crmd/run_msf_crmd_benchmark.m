function run_msf_crmd_benchmark(startIdx, endIdx, outSuffix)
% RUN_MSF_CRMD_BENCHMARK Full-resolution (1920x1080) validation & clean
% image benchmark comparing MSF_CRMD against existing MoireLab algorithms
% (Global_V6, V7_Final, Real_Calibrated) and classical literature baselines
% (Gaussian_LPF, GuidedFilter_Chroma).
%
% Strictly evaluates on held-out data/real_full/validation/ (61 pairs).
% Clean reference is used ONLY for metric computation, NEVER at inference.

thisDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(fileparts(thisDir)));
addpath(genpath(fullfile(projectRoot, 'matlab')));
addpath(fullfile(projectRoot, 'outputs', 'classical_final', 'real_calibration'));

metaPath = fullfile(projectRoot, 'data', 'real_full', 'validation', 'metadata.csv');
T = readtable(metaPath, 'TextType', 'string');
nTotal = height(T);

if nargin < 1 || isempty(startIdx), startIdx = 1; end
if nargin < 2 || isempty(endIdx), endIdx = nTotal; end
if nargin < 3 || isempty(outSuffix), outSuffix = ''; end

outDir = fullfile(projectRoot, 'outputs', 'msf_crmd');
if ~isfolder(outDir), mkdir(outDir); end

model = msf_crmd_load_model();
v6Cfg = v7_baselines(projectRoot);
v6Cfg = v6Cfg{2}; % Global_V6

methods = { ...
    'Identity', ...
    'Gaussian_LPF', ...
    'GuidedFilter_Chroma', ...
    'Global_V6', ...
    'V7_Final', ...
    'Real_Calibrated', ...
    'MSF_CRMD_MoireOnly', ...
    'MSF_CRMD_Full' ...
};

% Precompute evaluation frequency masks on 1080x1920 (evaluation-only!)
H = 1080; W = 1920;
fy = [0:(H/2 - 1), -(H/2):-1]' / H;
fx = [0:(W/2 - 1), -(W/2):-1] / W;
[FX, FY] = meshgrid(fx, fy);
FR = hypot(FX, FY);
evalMasks = struct( ...
    'moireY', (FR >= 0.06) & (FR <= 0.45), ...
    'moireC', (FR >= 0.04) & (FR <= 0.45) ...
);

realRows = {};
cleanRows = {};

fprintf('=== MSF_CRMD Benchmark: images %d..%d / %d ===\n', startIdx, endIdx, nTotal);

for idx = startIdx:endIdx
    srcId = char(T.SourceID(idx));
    sceneId = char(T.SceneID(idx));
    srcPath = fullfile(projectRoot, 'data', 'real_full', char(T.Corrupted_Path(idx)));
    tarPath = fullfile(projectRoot, 'data', 'real_full', char(T.Clean_Path(idx)));

    S = im2double(imread(srcPath));
    C = im2double(imread(tarPath));

    % Base reference error powers for Identity (evaluation-only)
    baseM = compute_eval_metrics(S, C, evalMasks, [], 0.0);

    % Run all methods on corrupted image S (blind inference)
    [outs, times] = run_all_methods(S, model, v6Cfg);
    for mIdx = 1:numel(methods)
        mName = methods{mIdx};
        met = compute_eval_metrics(outs{mIdx}, C, evalMasks, baseM, times(mIdx));
        realRows(end+1, :) = {idx, srcId, sceneId, mName, ...
            met.PSNR, met.PSNR - baseM.PSNR, met.SSIM, met.SSIM - baseM.SSIM, ...
            met.TotalMSE, met.DCMSE, met.ACMSE, met.ACMSERedPct, ...
            met.MoireBandRedPct, met.ChromaBandRedPct, ...
            met.EdgePresPct, met.HFPresPct, met.Runtime}; %#ok<AGROW>
    end

    % Run all methods on clean image C (clean-image distortion test)
    [cOuts, cTimes] = run_all_methods(C, model, v6Cfg);
    for mIdx = 1:numel(methods)
        mName = methods{mIdx};
        met = compute_eval_metrics(cOuts{mIdx}, C, evalMasks, [], cTimes(mIdx));
        cleanRows(end+1, :) = {idx, srcId, sceneId, mName, ...
            met.PSNR, met.SSIM, met.TotalMSE, met.DCMSE, met.ACMSE, ...
            met.EdgePresPct, met.HFPresPct, met.Runtime}; %#ok<AGROW>
    end

    if mod(idx - startIdx + 1, 5) == 0 || idx == endIdx
        fprintf('  Completed %d / %d (last=%s)\n', idx - startIdx + 1, endIdx - startIdx + 1, srcId);
    end
end

realTbl = cell2table(realRows, 'VariableNames', { ...
    'Index', 'SourceID', 'SceneID', 'Method', ...
    'PSNR', 'Delta_PSNR', 'SSIM', 'Delta_SSIM', ...
    'Total_MSE', 'DC_MSE', 'AC_MSE', 'AC_MSE_Red_Pct', ...
    'MoireBand_Red_Pct', 'ChromaBand_Red_Pct', ...
    'Edge_Pres_Pct', 'HF_Pres_Pct', 'Runtime_Sec'});

cleanTbl = cell2table(cleanRows, 'VariableNames', { ...
    'Index', 'SourceID', 'SceneID', 'Method', ...
    'Clean_PSNR', 'Clean_SSIM', 'Total_MSE', 'DC_MSE', 'AC_MSE', ...
    'Edge_Pres_Pct', 'HF_Pres_Pct', 'Runtime_Sec'});

if isempty(outSuffix)
    realCsv = fullfile(outDir, 'validation_metrics_fullres.csv');
    cleanCsv = fullfile(outDir, 'clean_metrics_fullres.csv');
else
    realCsv = fullfile(outDir, sprintf('validation_metrics_%s.csv', outSuffix));
    cleanCsv = fullfile(outDir, sprintf('clean_metrics_%s.csv', outSuffix));
end

writetable(realTbl, realCsv);
writetable(cleanTbl, cleanCsv);
fprintf('Saved %s and %s\n', realCsv, cleanCsv);
end

function [outs, times] = run_all_methods(I, model, v6Cfg)
outs = cell(1, 8);
times = zeros(1, 8);

% 1. Identity
outs{1} = I;
times(1) = 0.0;

% 2. Gaussian_LPF (classic literature lowpass baseline, sigma=1.0, zero-DC)
t = tic;
h = exp(-((-3:3).^2) / (2 * 1.0^2)); h = h / sum(h);
G = zeros(size(I));
for c = 1:3
    ch = conv2(conv2(pad_edge(I(:,:,c), 3), h, 'valid'), h', 'valid');
    ch = ch - (mean(ch(:)) - mean(I(:,:,c), 'all'));
    G(:,:,c) = min(1, max(0, ch));
end
outs{2} = G;
times(2) = toc(t);

% 3. GuidedFilter_Chroma (He et al. TPAMI 2013 literature baseline)
t = tic;
ycc = rgb2ycc(I);
ycc(:, :, 2) = msf_crmd_guided_filter(ycc(:, :, 1), ycc(:, :, 2), 8, 0.002);
ycc(:, :, 3) = msf_crmd_guided_filter(ycc(:, :, 1), ycc(:, :, 3), 8, 0.002);
outs{3} = ycc2rgb(ycc);
times(3) = toc(t);

% 4. Global_V6 (existing MoireLab)
t = tic;
[outs{4}, ~] = restore_moire_image(I, v6Cfg);
times(4) = toc(t);

% 5. V7_Final (existing MoireLab)
t = tic;
[outs{5}, ~] = restore_moire_v7(I);
times(5) = toc(t);

% 6. Real_Calibrated (existing MoireLab)
t = tic;
[outs{6}, ~] = restore_real_calibrated(I, 'full');
times(6) = toc(t);

% 7 & 8. MSF_CRMD_MoireOnly and MSF_CRMD_Full (single Stage 1 pass + Stage 2)
[rFull, dFull] = msf_crmd_restore(I, model, msf_crmd_options('enable_photometric', true));
outs{7} = dFull.MoireOnlyImage;
times(7) = dFull.Stage1Runtime;
outs{8} = rFull;
times(8) = dFull.Runtime;
end

function met = compute_eval_metrics(est, ref, evalMasks, baseM, runtimeSec)
diff = est - ref;
totalMSE = mean(diff(:).^2);
dcDiff = mean(mean(diff, 1), 2);
dcMSE = mean(dcDiff(:).^2);
acDiff = diff - dcDiff;
acMSE = mean(acDiff(:).^2);

if totalMSE < 1e-12
    psnrVal = 100.0;
else
    psnrVal = -10 * log10(totalMSE);
end

% Luma SSIM
yo = 0.299*est(:,:,1) + 0.587*est(:,:,2) + 0.114*est(:,:,3);
yc = 0.299*ref(:,:,1) + 0.587*ref(:,:,2) + 0.114*ref(:,:,3);
ssimVal = ssim(yo, yc);

% Edge preservation (%) on top-15% clean luma gradients
gxc = yc(:, 3:end) - yc(:, 1:end-2);
gyc = yc(3:end, :) - yc(1:end-2, :);
gxo = yo(:, 3:end) - yo(:, 1:end-2);
gyo = yo(3:end, :) - yo(1:end-2, :);
mag = hypot(gxc(2:end-1, :), gyc(:, 2:end-1));
thr = prctile(mag(:), 85);
mask = mag >= max(thr, 1e-4);
proj = sum((gxo(2:end-1, :) .* gxc(2:end-1, :) + gyo(:, 2:end-1) .* gyc(:, 2:end-1)) .* mask, 'all');
refE = sum((gxc(2:end-1, :).^2 + gyc(:, 2:end-1).^2) .* mask, 'all') + 1e-12;
edgePres = 100.0 * proj / refE;

% High-frequency luma preservation (%)
hfC = yc - box2(yc);
hfO = yo - box2(yo);
hfPres = 100.0 * norm(hfO(:)) / (norm(hfC(:)) + 1e-12);

% Moire band residual power (evaluation-only!)
diffYcc = rgb2ycc(est) - rgb2ycc(ref);
pY = sum(abs(fft2(diffYcc(:,:,1))).^2 .* evalMasks.moireY, 'all');
pCb = sum(abs(fft2(diffYcc(:,:,2))).^2 .* evalMasks.moireC, 'all');
pCr = sum(abs(fft2(diffYcc(:,:,3))).^2 .* evalMasks.moireC, 'all');
moirePow = pY + pCb + pCr;
chromaPow = pCb + pCr;

if isempty(baseM)
    acRed = 0.0;
    moireRed = 0.0;
    chromaRed = 0.0;
else
    acRed = 100.0 * (1.0 - acMSE / max(baseM.ACMSE, 1e-12));
    moireRed = 100.0 * (1.0 - moirePow / max(baseM.MoirePow, 1e-12));
    chromaRed = 100.0 * (1.0 - chromaPow / max(baseM.ChromaPow, 1e-12));
end

met = struct( ...
    'PSNR', psnrVal, 'SSIM', ssimVal, ...
    'TotalMSE', totalMSE, 'DCMSE', dcMSE, 'ACMSE', acMSE, ...
    'ACMSERedPct', acRed, ...
    'MoirePow', moirePow, 'ChromaPow', chromaPow, ...
    'MoireBandRedPct', moireRed, 'ChromaBandRedPct', chromaRed, ...
    'EdgePresPct', edgePres, 'HFPresPct', hfPres, ...
    'Runtime', runtimeSec ...
);
end

function ycc = rgb2ycc(img)
r = img(:,:,1); g = img(:,:,2); b = img(:,:,3);
ycc = cat(3, ...
     0.299000*r + 0.587000*g + 0.114000*b, ...
    -0.168736*r - 0.331264*g + 0.500000*b, ...
     0.500000*r - 0.418688*g - 0.081312*b);
end

function rgb = ycc2rgb(ycc)
y = ycc(:,:,1); cb = ycc(:,:,2); cr = ycc(:,:,3);
rgb = min(1, max(0, cat(3, ...
    y + 1.402000*cr, ...
    y - 0.344136*cb - 0.714136*cr, ...
    y + 1.772000*cb)));
end

function p = pad_edge(img, r)
[H, W] = size(img);
iy = [ones(1, r), 1:H, repmat(H, 1, r)];
ix = [ones(1, r), 1:W, repmat(W, 1, r)];
p = img(iy, ix);
end

function b = box2(img)
[H, W] = size(img);
p = pad_edge(img, 2);
S = zeros(H + 5, W + 5);
S(2:end, 2:end) = cumsum(cumsum(p, 1), 2);
b = (S(6:end, 6:end) - S(1:end-5, 6:end) - S(6:end, 1:end-5) + S(1:end-5, 1:end-5)) / 25.0;
end
