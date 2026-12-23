function results = test_msf_crmd()
% TEST_MSF_CRMD Unit tests for MSF_CRMD classical real Moire restoration.

fprintf('=== Running MSF_CRMD Unit Tests ===\n');
thisDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(thisDir));
addpath(genpath(fullfile(projectRoot, 'src', 'classical')));

tests = { ...
    'model_load_and_shapes', @test_model_load_and_shapes; ...
    'no_builtin_fft2_and_hermitian', @test_no_builtin_fft2_and_hermitian; ...
    'wola_identity_non_pow2', @test_wola_identity_non_pow2; ...
    'zero_dc_invariance', @test_zero_dc_invariance; ...
    'guided_filter_edge_preservation', @test_guided_filter_edge_preservation; ...
    'chromatic_moire_suppression', @test_chromatic_moire_suppression; ...
    'full_res_and_determinism', @test_full_res_and_determinism; ...
    'clean_real_image_preservation', @test_clean_real_image_preservation; ...
    'tone_stage_parity_and_modes', @test_tone_stage_parity_and_modes ...
};

nTests = size(tests, 1);
passed = 0;
results = struct('Name', {}, 'Passed', {}, 'Message', {});

for i = 1:nTests
    name = tests{i, 1};
    fn = tests{i, 2};
    try
        msg = fn(projectRoot);
        passed = passed + 1;
        results(i) = struct('Name', name, 'Passed', true, 'Message', msg);
        fprintf('[PASS] %s: %s\n', name, msg);
    catch ME
        results(i) = struct('Name', name, 'Passed', false, 'Message', ME.message);
        fprintf('[FAIL] %s: %s\n', name, ME.message);
    end
end

fprintf('=== MSF_CRMD Unit Tests: %d / %d PASSED ===\n', passed, nTests);
assert(passed == nTests, 'MoireLab:MSF_CRMD:TestsFailed', ...
    'Only %d/%d MSF_CRMD unit tests passed.', passed, nTests);
end

function msg = test_model_load_and_shapes(~)
m = msf_crmd_load_model();
assert(startsWith(m.algorithm, 'MSF_CRMD'));
assert(m.tile_size == 512 && m.stride == 256);
assert(isequal(size(m.W_wiener), [14, 3, 3]), 'Unexpected W_wiener shape.');
assert(isequal(size(m.W_global), [79, 3]), 'Unexpected W_global shape.');
assert(isequal(size(m.W_local), [55, 3]), 'Unexpected W_local shape.');
assert(all(isfinite(m.W_wiener(:))) && all(isfinite(m.W_global(:))) && all(isfinite(m.W_local(:))));
% High-frequency chroma Wiener diagonal must be strongly damped (< 0.25)
assert(m.W_wiener(14, 2, 2) < 0.25 && m.W_wiener(14, 3, 3) < 0.25, ...
    'Expected strong high-frequency chroma Wiener damping.');
msg = sprintf('%s: W_wiener=[14x3x3], W_global=[79x3], W_local=[55x3]', m.algorithm);
end

function msg = test_no_builtin_fft2_and_hermitian(projectRoot)
srcPath = fullfile(projectRoot, 'src', 'classical', 'msf_crmd', 'msf_crmd_restore.m');
txt = fileread(srcPath);
% Ensure no standalone built-in fft2( or ifft2( calls (only custom_fft2 / custom_ifft2)
toks = regexp(txt, '(?<![a-zA-Z0-9_])i?fft2\s*\(', 'match');
assert(isempty(toks), 'Found forbidden built-in fft2/ifft2 call in msf_crmd_restore.m');

rng(42);
I = 0.2 + 0.6 * rand(256, 256, 3);
[R, d] = msf_crmd_restore(I);
assert(strcmp(d.FFTMethod, 'vectorized'));
assert(d.ImaginaryResidual < 1e-12, 'Imaginary residual too large: %.3e', d.ImaginaryResidual);
assert(isequal(size(R), size(I)) && all(R(:) >= 0 & R(:) <= 1));
msg = sprintf('0 built-in fft2 calls, max imag residual=%.2e', d.ImaginaryResidual);
end

function msg = test_wola_identity_non_pow2(~)
rng(7);
I = 0.15 + 0.7 * rand(300, 420, 3);
m = msf_crmd_load_model();
for b = 1:size(m.W_wiener, 1)
    m.W_wiener(b, :, :) = eye(3);
end
m.edge_sigma = 0;
m.chroma_guide_blend = 0;
[R, ~] = msf_crmd_restore(I, m, msf_crmd_options('enable_photometric', false));
maxErr = max(abs(R(:) - I(:)));
assert(maxErr < 1e-5, 'WOLA identity error too high: %.3e', maxErr);
msg = sprintf('300x420 non-pow2 WOLA identity maxErr=%.2e', maxErr);
end

function msg = test_zero_dc_invariance(~)
rng(11);
I = 0.2 + 0.6 * rand(320, 480, 3);
[R, ~] = msf_crmd_restore(I, [], msf_crmd_options('enable_photometric', false));
dcDiff = max(abs(squeeze(mean(mean(R, 1), 2)) - squeeze(mean(mean(I, 1), 2))));
assert(dcDiff < 1e-5, 'MoireOnly shifted DC by %.3e', dcDiff);
msg = sprintf('MoireOnly max RGB DC shift=%.2e', dcDiff);
end

function msg = test_guided_filter_edge_preservation(~)
[xx, ~] = meshgrid(1:128, 1:128);
guide = double(xx > 64);
rng(3);
noisy = guide + 0.08 * randn(128, 128);
q = msf_crmd_guided_filter(guide, noisy, 6, 1e-3);
stepBefore = mean(guide(:, 70)) - mean(guide(:, 58));
stepAfter = mean(q(:, 70)) - mean(q(:, 58));
varBefore = var(noisy(:, 10:50), 0, 'all');
varAfter = var(q(:, 10:50), 0, 'all');
assert(stepAfter > 0.95 * stepBefore, 'Guided filter blurred step edge.');
assert(varAfter < 0.25 * varBefore, 'Guided filter did not smooth flat noise.');
msg = sprintf('step preserved=%.1f%%, flat var reduced=%.1f%%', ...
    100 * stepAfter / stepBefore, 100 * (1 - varAfter / varBefore));
end

function msg = test_chromatic_moire_suppression(~)
[xx, yy] = meshgrid(0:511, 0:511);
base = cat(3, ...
    0.45 + 0.15 * sin(2 * pi * xx / 256), ...
    0.45 + 0.10 * cos(2 * pi * yy / 256), ...
    0.45 + 0.12 * sin(2 * pi * (xx + yy) / 300));
% Inject strong high-frequency chromatic LCD moire (f = 0.22 cyc/px)
moire = 0.12 * sin(2 * pi * (0.20 * xx + 0.10 * yy));
corrupted = min(1, max(0, cat(3, base(:,:,1) + moire, base(:,:,2) - 0.5*moire, base(:,:,3) - moire)));

[R, ~] = msf_crmd_restore(corrupted, [], msf_crmd_options('enable_photometric', false));

% Measure chromatic moire band power using custom_fft2
diff0 = corrupted - base;
diff1 = R - base;
cb0 = -0.168736*diff0(:,:,1) - 0.331264*diff0(:,:,2) + 0.5*diff0(:,:,3);
cr0 =  0.5*diff0(:,:,1) - 0.418688*diff0(:,:,2) - 0.081312*diff0(:,:,3);
cb1 = -0.168736*diff1(:,:,1) - 0.331264*diff1(:,:,2) + 0.5*diff1(:,:,3);
cr1 =  0.5*diff1(:,:,1) - 0.418688*diff1(:,:,2) - 0.081312*diff1(:,:,3);

p0 = sum(abs(custom_fft2(cb0, 'vectorized')).^2 + abs(custom_fft2(cr0, 'vectorized')).^2, 'all');
p1 = sum(abs(custom_fft2(cb1, 'vectorized')).^2 + abs(custom_fft2(cr1, 'vectorized')).^2, 'all');
redPct = 100 * (1 - p1 / p0);
psnr0 = -10 * log10(mean((corrupted(:) - base(:)).^2));
psnr1 = -10 * log10(mean((R(:) - base(:)).^2));
assert(redPct >= 80.0, 'Chromatic moire suppression < 80%%: %.2f%%', redPct);
assert(psnr1 > psnr0 + 3.0, 'PSNR gain on synthetic chromatic moire too small: %.2f dB', psnr1 - psnr0);
msg = sprintf('Chroma moire power reduction=%.1f%%, dPSNR=%+.2f dB', redPct, psnr1 - psnr0);
end

function msg = test_full_res_and_determinism(projectRoot)
metaPath = fullfile(projectRoot, 'data', 'fhdmi_sample', 'train', 'metadata.csv');
T = readtable(metaPath, 'TextType', 'string');
imgPath = fullfile(projectRoot, 'data', 'fhdmi_sample', char(T.Corrupted_Path(1)));
I = im2double(imread(imgPath));
m = msf_crmd_load_model();
[R1, d1] = msf_crmd_restore(I, m, msf_crmd_options('enable_photometric', false));
[R2, ~]  = msf_crmd_restore(I, m, msf_crmd_options('enable_photometric', false));
[Rf, df] = msf_crmd_restore(I, m, msf_crmd_options('enable_photometric', true));
assert(isequal(size(R1), [1080, 1920, 3]) && isequal(size(Rf), [1080, 1920, 3]));
assert(isequal(R1, R2), 'MSF_CRMD is not deterministic.');
assert(strcmp(d1.Mode, 'MSF_CRMD_MoireOnly') && strcmp(df.Mode, 'MSF_CRMD_Full'));
msg = sprintf('1920x1080 exact, deterministic, MoireOnly=%.2fs (%d tiles), Full=%.2fs', ...
    d1.Runtime, d1.TileCount, df.Runtime);
end

function msg = test_clean_real_image_preservation(projectRoot)
metaPath = fullfile(projectRoot, 'data', 'fhdmi_sample', 'train', 'metadata.csv');
T = readtable(metaPath, 'TextType', 'string');
cleanPath = fullfile(projectRoot, 'data', 'fhdmi_sample', char(T.Clean_Path(201)));
C = im2double(imread(cleanPath));
[R, ~] = msf_crmd_restore(C, [], msf_crmd_options('enable_photometric', false));
psnrVal = -10 * log10(max(mean((R(:) - C(:)).^2), 1e-12));

yc = 0.299*C(:,:,1) + 0.587*C(:,:,2) + 0.114*C(:,:,3);
yo = 0.299*R(:,:,1) + 0.587*R(:,:,2) + 0.114*R(:,:,3);
gxc = yc(:, 3:end) - yc(:, 1:end-2); gyc = yc(3:end, :) - yc(1:end-2, :);
gxo = yo(:, 3:end) - yo(:, 1:end-2); gyo = yo(3:end, :) - yo(1:end-2, :);
mag = hypot(gxc(2:end-1, :), gyc(:, 2:end-1));
thr = prctile(mag(:), 85);
mask = mag >= max(thr, 1e-4);
proj = sum((gxo(2:end-1, :) .* gxc(2:end-1, :) + gyo(:, 2:end-1) .* gyc(:, 2:end-1)) .* mask, 'all');
refE = sum((gxc(2:end-1, :).^2 + gyc(:, 2:end-1).^2) .* mask, 'all') + 1e-12;
edgePct = 100 * proj / refE;

assert(psnrVal >= 38.0, 'Clean image PSNR too low: %.2f dB', psnrVal);
assert(edgePct >= 90.0, 'Clean image edge preservation < 90%%: %.1f%%', edgePct);
msg = sprintf('Clean real 1920x1080 PSNR=%.2f dB, edge=%.1f%%', psnrVal, edgePct);
end

function msg = test_tone_stage_parity_and_modes(projectRoot)
% Tone-curve Stage 2: MATLAB/Python parity, default mode unchanged, explicit selection.
F = load(fullfile(projectRoot, 'checkpoints', 'classical', 'parity_fixture.mat'));
tm = msf_crmd_load_tone_model();
R = msf_crmd_tone_curve(F.X, F.X, tm);
d = max(abs(R - F.R_python), [], 'all');
assert(d < 1e-10, 'Tone parity with Python failed: %.3e', d);
X = F.X;
[a, da] = msf_crmd_restore(X, [], msf_crmd_options('enable_photometric', true));
[b, ~] = msf_crmd_restore(X, [], msf_crmd_options('enable_photometric', true, 'photometric_model', 'dc'));
[c, dc] = msf_crmd_restore(X, [], msf_crmd_options('enable_photometric', true, 'photometric_model', 'tone'));
assert(isequal(a, b) && strcmp(da.Mode, 'MSF_CRMD_Full'), 'Default photometric stage changed.');
assert(strcmp(dc.Mode, 'MSF_CRMD_Full_Tone') && isequal(dc.MoireOnlyImage, da.MoireOnlyImage));
assert(all(c(:) >= 0 & c(:) <= 1) && isequal(size(c), size(X)));
threw = false;
try
    msf_crmd_restore(X, [], msf_crmd_options('enable_photometric', true, 'photometric_model', 'x'));
catch
    threw = true;
end
assert(threw, 'Unknown photometric_model was accepted.');
msg = sprintf('parity max|diff|=%.2e, default==dc, tone mode selectable', d);
end
