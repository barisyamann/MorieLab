function result = demo_classical(name)
% DEMO_CLASSICAL  Yöntem 1 (klasik) tek bir TIP2018 örneğinde, adım adım.
%
%   1. Kendi 2-B FFT'miz (radix-2, custom_fft2) MATLAB'ın fft2'siyle karşılaştırılır.
%   2. Girdinin ve temiz referansın genlik spektrumları: moiré, spektrumda parlak tepeler olarak görünür.
%   3. MSF_CRMD iki modda çalıştırılır:
%        moire_only: yalnız frekans alanında moiré bastırma (Fourier filtresi)
%        full_dc   : + görüntü başına renk / ton düzeltmesi
%   4. PSNR ve SSIM kendi metrik fonksiyonlarımızla (custom_psnr, custom_ssim) hesaplanır.
%
%   main('demo') ya da demo_classical('image_test_part006_00006367')

if nargin < 1 || isempty(name)
    name = 'image_test_part006_00006367';
end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
sampleDir = fullfile(root, 'data', 'tip2018_sample', 'png');
I = imread(fullfile(sampleDir, 'input', [name '.png']));
T = imread(fullfile(sampleDir, 'target', [name '.png']));
X = im2double(I);
Y = im2double(T);

% 1) kendi FFT'miz = MATLAB fft2 ?
g = 0.299 * X(:, :, 1) + 0.587 * X(:, :, 2) + 0.114 * X(:, :, 3);
tic; Fc = custom_fft2(g, 'vectorized'); tCustom = toc;
err = max(abs(Fc(:) - reshape(fft2(g), [], 1))) / max(abs(Fc(:)));
fprintf('Kendi FFT''miz (256x256, vektörize radix-2): %.1f ms, fft2 ile bağıl fark %.1e\n', 1000 * tCustom, err);

% 2) spektrumlar (DC ortada, logaritmik genlik)
spec = @(A) custom_log_magnitude(custom_fftshift2(custom_fft2( ...
    0.299 * A(:, :, 1) + 0.587 * A(:, :, 2) + 0.114 * A(:, :, 3) - mean(A(:)), 'vectorized')));
Sx = spec(X);
Sy = spec(Y);

% 3) MSF_CRMD
model = msf_crmd_load_model();
modes = {'moire_only', 'full_dc'};
titles = {'Klasik: yalnız Fourier', 'Klasik: Fourier + renk'};
R = cell(1, 2);
for k = 1:2
    if k == 1
        opts = msf_crmd_options('enable_photometric', false);
    else
        opts = msf_crmd_options('enable_photometric', true, 'photometric_model', 'dc');
    end
    tic;
    R{k} = im2double(im2uint8(min(max(msf_crmd_restore(I, model, opts), 0), 1)));   % 8 bit, PNG ile aynı
    fprintf('%-24s %.2f s\n', modes{k}, toc);
end

% 4) metrikler
fprintf('\n%-26s %9s %8s %7s\n', 'Görüntü', 'PSNR', 'Kazanç', 'SSIM');
pIn = custom_psnr(X, Y);
fprintf('%-26s %6.2f dB %8s %7.3f\n', 'Giriş (moiré)', pIn, '', custom_ssim(X, Y));
result = struct('name', name, 'psnr_in', pIn);
for k = 1:2
    p = custom_psnr(R{k}, Y);
    fprintf('%-26s %6.2f dB %+8.2f %7.3f\n', titles{k}, p, p - pIn, custom_ssim(R{k}, Y));
    result.(modes{k}) = p;
end

% şekil
f = figure('Name', ['MoireLab klasik demo: ' name], 'Position', [100 100 1200 560]);
tiledlayout(f, 2, 4, 'TileSpacing', 'compact');
imgs = {X, R{1}, R{2}, Y};
names = {sprintf('Giriş %.2f dB', pIn), sprintf('%s %.2f dB', titles{1}, result.moire_only), ...
         sprintf('%s %.2f dB', titles{2}, result.full_dc), 'Referans (temiz)'};
for k = 1:4
    nexttile; imshow(imgs{k}); title(names{k}, 'FontSize', 9);
end
lim = [pct(Sy, 1), pct(Sx, 99.9)];
nexttile; imagesc(Sx, lim); axis image off; colormap(gca, 'hot'); title('log |F| girdi (kendi FFT''miz)', 'FontSize', 9);
nexttile; imagesc(spec(R{1}), lim); axis image off; colormap(gca, 'hot'); title('log |F| yalnız Fourier', 'FontSize', 9);
nexttile; imagesc(spec(R{2}), lim); axis image off; colormap(gca, 'hot'); title('log |F| Fourier + renk', 'FontSize', 9);
nexttile; imagesc(Sy, lim); axis image off; colormap(gca, 'hot'); title('log |F| referans', 'FontSize', 9);
outDir = fullfile(root, 'outputs');
if ~exist(outDir, 'dir'), mkdir(outDir); end
outPath = fullfile(outDir, ['klasik_' name '.png']);
exportgraphics(f, outPath, 'Resolution', 120);
fprintf('\nŞekil: %s\n', outPath);
end


function v = pct(A, p)
% yüzdelik (araç kutusu gerektirmeden)
s = sort(A(:));
v = s(max(1, round(p / 100 * numel(s))));
end
