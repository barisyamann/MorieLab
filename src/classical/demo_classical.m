function result = demo_classical(name)
% DEMO_CLASSICAL  Method 1 (classical) on one TIP2018 sample, step by step.
%
%   1. Our own 2-D FFT (radix-2, custom_fft2) is compared with MATLAB's fft2.
%   2. Magnitude spectra of the input and the clean reference: moire shows up as bright peaks.
%   3. MSF_CRMD runs in two modes:
%        moire_only: frequency-domain moire suppression only (Fourier filter)
%        full_dc   : + per-image colour / tone correction
%   4. PSNR and SSIM are computed with our own metric functions (custom_psnr, custom_ssim).
%
%   main('demo') or demo_classical('image_test_part006_00006367')

if nargin < 1 || isempty(name)
    name = 'image_test_part006_00006367';
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
sampleDir = fullfile(root, 'data', 'tip2018_sample', 'png');
I = imread(fullfile(sampleDir, 'input', [name '.png']));
T = imread(fullfile(sampleDir, 'target', [name '.png']));
X = im2double(I);
Y = im2double(T);

% 1) our FFT = MATLAB fft2 ?
g = 0.299 * X(:, :, 1) + 0.587 * X(:, :, 2) + 0.114 * X(:, :, 3);
tic; Fc = custom_fft2(g, 'vectorized'); tCustom = toc;
err = max(abs(Fc(:) - reshape(fft2(g), [], 1))) / max(abs(Fc(:)));
fprintf('Our FFT (256x256, vectorised radix-2): %.1f ms, relative difference to fft2 %.1e\n', 1000 * tCustom, err);

% 2) spectra (DC centred, log magnitude)
spec = @(A) custom_log_magnitude(custom_fftshift2(custom_fft2( ...
    0.299 * A(:, :, 1) + 0.587 * A(:, :, 2) + 0.114 * A(:, :, 3) - mean(A(:)), 'vectorized')));
Sx = spec(X);
Sy = spec(Y);

% 3) MSF_CRMD
model = msf_crmd_load_model();
modes = {'moire_only', 'full_dc'};
titles = {'Classical: Fourier only', 'Classical: Fourier + colour'};
R = cell(1, 2);
for k = 1:2
    if k == 1
        opts = msf_crmd_options('enable_photometric', false);
    else
        opts = msf_crmd_options('enable_photometric', true, 'photometric_model', 'dc');
    end
    tic;
    R{k} = im2double(im2uint8(min(max(msf_crmd_restore(I, model, opts), 0), 1)));   % 8-bit, same as the PNG
    fprintf('%-24s %.2f s\n', modes{k}, toc);
end

% 4) metrics
fprintf('\n%-28s %9s %8s %7s\n', 'Image', 'PSNR', 'Gain', 'SSIM');
pIn = custom_psnr(X, Y);
fprintf('%-28s %6.2f dB %8s %7.3f\n', 'Input (moire)', pIn, '', custom_ssim(X, Y));
result = struct('name', name, 'psnr_in', pIn);
for k = 1:2
    p = custom_psnr(R{k}, Y);
    fprintf('%-28s %6.2f dB %+8.2f %7.3f\n', titles{k}, p, p - pIn, custom_ssim(R{k}, Y));
    result.(modes{k}) = p;
end

% figure
f = figure('Name', ['MoireLab classical demo: ' name], 'Position', [100 100 1200 560]);
tiledlayout(f, 2, 4, 'TileSpacing', 'compact');
imgs = {X, R{1}, R{2}, Y};
names = {sprintf('Input %.2f dB', pIn), sprintf('%s %.2f dB', titles{1}, result.moire_only), ...
         sprintf('%s %.2f dB', titles{2}, result.full_dc), 'Reference (clean)'};
for k = 1:4
    nexttile; imshow(imgs{k}); title(names{k}, 'FontSize', 9);
end
lim = [pct(Sy, 1), pct(Sx, 99.9)];
nexttile; imagesc(Sx, lim); axis image off; colormap(gca, 'hot'); title('log |F| input (our FFT)', 'FontSize', 9);
nexttile; imagesc(spec(R{1}), lim); axis image off; colormap(gca, 'hot'); title('log |F| Fourier only', 'FontSize', 9);
nexttile; imagesc(spec(R{2}), lim); axis image off; colormap(gca, 'hot'); title('log |F| Fourier + colour', 'FontSize', 9);
nexttile; imagesc(Sy, lim); axis image off; colormap(gca, 'hot'); title('log |F| reference', 'FontSize', 9);
outDir = fullfile(root, 'outputs');
if ~exist(outDir, 'dir'), mkdir(outDir); end
outPath = fullfile(outDir, ['classical_' name '.png']);
exportgraphics(f, outPath, 'Resolution', 120);
fprintf('\nFigure: %s\n', outPath);
end


function v = pct(A, p)
% percentile (without needing a toolbox)
s = sort(A(:));
v = s(max(1, round(p / 100 * numel(s))));
end
