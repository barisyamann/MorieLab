function run_msf_crmd_v2_only(startIdx, endIdx, outSuffix, adaptive, indices, guideScale)
% RUN_MSF_CRMD_V2_ONLY Fast 61-image validation & clean-control evaluator
% for MSF_CRMD v2 (MoireOnly + Full), using the exact same metric definitions
% as run_msf_crmd_benchmark.m so results merge cleanly with the 6 frozen baselines.
% An optional guideScale sets the fraction of the frozen chroma guide blend.

thisDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(fileparts(thisDir)));
addpath(genpath(fullfile(projectRoot, 'matlab')), '-end');

metaPath = fullfile(projectRoot, 'data', 'real_full', 'validation', 'metadata.csv');
T = readtable(metaPath, 'TextType', 'string');
nTotal = height(T);

if nargin < 1 || isempty(startIdx), startIdx = 1; end
if nargin < 2 || isempty(endIdx), endIdx = nTotal; end
if nargin < 3 || isempty(outSuffix), outSuffix = 'v2'; end
if nargin < 4, adaptive = false; end
if nargin < 5, indices = startIdx:endIdx; end

outDir = fullfile(projectRoot, 'outputs', 'msf_crmd');
model = msf_crmd_load_model();

H = 1080; W = 1920;
fy = [0:(H/2 - 1), -(H/2):-1]' / H;
fx = [0:(W/2 - 1), -(W/2):-1] / W;
[FX, FY] = meshgrid(fx, fy);
FR = hypot(FX, FY);
evalMasks = struct('moireY', (FR >= 0.06) & (FR <= 0.45), 'moireC', (FR >= 0.04) & (FR <= 0.45));

realRows = {};
cleanRows = {};
methods = {'MSF_CRMD_MoireOnly', 'MSF_CRMD_Full'};
if adaptive
    outDir = fullfile(outDir, 'adaptive_wiener');
    if ~isfolder(outDir), mkdir(outDir); end
    methods = {'Adaptive_MoireOnly', 'Adaptive_Full'};
end
options = msf_crmd_options('enable_photometric', true, 'adaptive_wiener', adaptive);
if nargin >= 6
    validateattributes(guideScale, {'numeric'}, {'scalar','real','finite','>=',0,'<=',1});
    model.chroma_guide_blend = guideScale * model.chroma_guide_blend;
    outDir = fullfile(projectRoot, 'outputs', 'msf_crmd', 'chroma_guide');
    if ~isfolder(outDir), mkdir(outDir); end
end

for k = 1:numel(indices)
    idx = indices(k);
    srcId = char(T.SourceID(idx));
    sceneId = char(T.SceneID(idx));
    S = im2double(imread(fullfile(projectRoot, 'data', 'real_full', char(T.Corrupted_Path(idx)))));
    C = im2double(imread(fullfile(projectRoot, 'data', 'real_full', char(T.Clean_Path(idx)))));

    baseM = compute_eval_metrics(S, C, evalMasks, [], 0.0);

    [rFull, dFull] = msf_crmd_restore(S, model, options);
    outs = {dFull.MoireOnlyImage, rFull};
    times = [dFull.Stage1Runtime, dFull.Runtime];
    for mIdx = 1:2
        met = compute_eval_metrics(outs{mIdx}, C, evalMasks, baseM, times(mIdx));
        realRows(end+1, :) = {idx, srcId, sceneId, methods{mIdx}, ...
            met.PSNR, met.PSNR - baseM.PSNR, met.SSIM, met.SSIM - baseM.SSIM, ...
            met.TotalMSE, met.DCMSE, met.ACMSE, met.ACMSERedPct, ...
            met.MoireBandRedPct, met.ChromaBandRedPct, ...
            met.EdgePresPct, met.HFPresPct, met.Runtime}; %#ok<AGROW>
    end

    [cFull, dcFull] = msf_crmd_restore(C, model, options);
    cOuts = {dcFull.MoireOnlyImage, cFull};
    cTimes = [dcFull.Stage1Runtime, dcFull.Runtime];
    for mIdx = 1:2
        met = compute_eval_metrics(cOuts{mIdx}, C, evalMasks, [], cTimes(mIdx));
        cleanRows(end+1, :) = {idx, srcId, sceneId, methods{mIdx}, ...
            met.PSNR, met.SSIM, met.TotalMSE, met.DCMSE, met.ACMSE, ...
            met.EdgePresPct, met.HFPresPct, met.Runtime}; %#ok<AGROW>
    end

    fprintf('  v2 %s: %d / %d, source %s\n', outSuffix, k, numel(indices), srcId);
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

writetable(realTbl, fullfile(outDir, sprintf('validation_metrics_v2_%s.csv', outSuffix)));
writetable(cleanTbl, fullfile(outDir, sprintf('clean_metrics_v2_%s.csv', outSuffix)));
end

function met = compute_eval_metrics(est, ref, evalMasks, baseM, runtimeSec)
diff = est - ref;
totalMSE = mean(diff(:).^2);
dcDiff = mean(mean(diff, 1), 2);
dcMSE = mean(dcDiff(:).^2);
acDiff = diff - dcDiff;
acMSE = mean(acDiff(:).^2);
if totalMSE < 1e-12, psnrVal = 100.0; else, psnrVal = -10 * log10(totalMSE); end
yo = 0.299*est(:,:,1) + 0.587*est(:,:,2) + 0.114*est(:,:,3);
yc = 0.299*ref(:,:,1) + 0.587*ref(:,:,2) + 0.114*ref(:,:,3);
ssimVal = ssim(yo, yc);
gxc = yc(:, 3:end) - yc(:, 1:end-2); gyc = yc(3:end, :) - yc(1:end-2, :);
gxo = yo(:, 3:end) - yo(:, 1:end-2); gyo = yo(3:end, :) - yo(1:end-2, :);
mag = hypot(gxc(2:end-1, :), gyc(:, 2:end-1));
thr = prctile(mag(:), 85);
mask = mag >= max(thr, 1e-4);
proj = sum((gxo(2:end-1, :) .* gxc(2:end-1, :) + gyo(:, 2:end-1) .* gyc(:, 2:end-1)) .* mask, 'all');
refE = sum((gxc(2:end-1, :).^2 + gyc(:, 2:end-1).^2) .* mask, 'all') + 1e-12;
edgePres = 100.0 * proj / refE;
hfC = yc - box2(yc); hfO = yo - box2(yo);
hfPres = 100.0 * norm(hfO(:)) / (norm(hfC(:)) + 1e-12);
diffYcc = rgb2ycc(est) - rgb2ycc(ref);
pY = sum(abs(fft2(diffYcc(:,:,1))).^2 .* evalMasks.moireY, 'all');
pCb = sum(abs(fft2(diffYcc(:,:,2))).^2 .* evalMasks.moireC, 'all');
pCr = sum(abs(fft2(diffYcc(:,:,3))).^2 .* evalMasks.moireC, 'all');
moirePow = pY + pCb + pCr; chromaPow = pCb + pCr;
if isempty(baseM)
    acRed = 0; moireRed = 0; chromaRed = 0;
else
    acRed = 100 * (1 - acMSE / max(baseM.ACMSE, 1e-12));
    moireRed = 100 * (1 - moirePow / max(baseM.MoirePow, 1e-12));
    chromaRed = 100 * (1 - chromaPow / max(baseM.ChromaPow, 1e-12));
end
met = struct('PSNR', psnrVal, 'SSIM', ssimVal, 'TotalMSE', totalMSE, 'DCMSE', dcMSE, 'ACMSE', acMSE, ...
    'ACMSERedPct', acRed, 'MoirePow', moirePow, 'ChromaPow', chromaPow, ...
    'MoireBandRedPct', moireRed, 'ChromaBandRedPct', chromaRed, ...
    'EdgePresPct', edgePres, 'HFPresPct', hfPres, 'Runtime', runtimeSec);
end

function ycc = rgb2ycc(img)
r = img(:,:,1); g = img(:,:,2); b = img(:,:,3);
ycc = cat(3, 0.299*r+0.587*g+0.114*b, -0.168736*r-0.331264*g+0.5*b, 0.5*r-0.418688*g-0.081312*b);
end

function b = box2(img)
[H, W] = size(img);
iy = [1 1 1:H H H]; ix = [1 1 1:W W W];
p = img(iy, ix);
S = zeros(H + 5, W + 5); S(2:end, 2:end) = cumsum(cumsum(p, 1), 2);
b = (S(6:end, 6:end) - S(1:end-5, 6:end) - S(6:end, 1:end-5) + S(1:end-5, 1:end-5)) / 25.0;
end
