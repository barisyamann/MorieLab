function render_msf_crmd_visuals()
% RENDER_MSF_CRMD_VISUALS Generate side-by-side visual comparison panels
% on 4 representative full-resolution (1920x1080) held-out validation images
% comparing Identity, V7_Final, Real_Calibrated, MSF_CRMD_MoireOnly,
% MSF_CRMD_Full, and Clean Reference (showing zoomed 384x384 moire crops
% and 4x magnified residual error maps).

thisDir = fileparts(mfilename('fullpath'));
projectRoot = fileparts(fileparts(fileparts(thisDir)));
addpath(genpath(fullfile(projectRoot, 'matlab')));
addpath(fullfile(projectRoot, 'outputs', 'classical_final', 'real_calibration'));

outDir = fullfile(projectRoot, 'outputs', 'msf_crmd');
metaPath = fullfile(projectRoot, 'data', 'real_full', 'validation', 'metadata.csv');
T = readtable(metaPath, 'TextType', 'string');
model = msf_crmd_load_model();

% Pick 4 evenly spaced held-out validation images
pickIdx = [1, 18, 36, 54];
cropSz = 384;

fig = figure('Visible', 'off', 'Position', [50, 50, 2100, 1450], 'Color', 'w');
colTitles = {'Corrupted (Identity)', 'V7_Final', 'Real_Calibrated', ...
    'MSF_CRMD_MoireOnly', 'MSF_CRMD_Full', 'Clean Reference'};

for r = 1:numel(pickIdx)
    idx = pickIdx(r);
    srcId = char(T.SourceID(idx));
    S = im2double(imread(fullfile(projectRoot, 'data', 'real_full', char(T.Corrupted_Path(idx)))));
    C = im2double(imread(fullfile(projectRoot, 'data', 'real_full', char(T.Clean_Path(idx)))));

    [Rv7, ~] = restore_moire_v7(S);
    [Rrc, ~] = restore_real_calibrated(S, 'full');
    [Rfull, dFull] = msf_crmd_restore(S, model, msf_crmd_options('enable_photometric', true));
    Rmo = dFull.MoireOnlyImage;

    % Center crop where moire & screen structure are prominent
    [H, W, ~] = size(S);
    y0 = round((H - cropSz) / 2);
    x0 = round((W - cropSz) / 2);
    yr = y0:(y0 + cropSz - 1);
    xr = x0:(x0 + cropSz - 1);

    imgs = {S, Rv7, Rrc, Rmo, Rfull, C};
    for c = 1:6
        ax = subplot(numel(pickIdx), 6, (r - 1) * 6 + c);
        patch = imgs{c}(yr, xr, :);
        imshow(patch, 'Parent', ax);
        if c < 6
            pVal = -10 * log10(max(mean((imgs{c}(:) - C(:)).^2), 1e-12));
            lbl = sprintf('%.2f dB', pVal);
        else
            lbl = 'Reference';
        end
        if r == 1
            title(ax, sprintf('%s\n%s', colTitles{c}, lbl), 'Interpreter', 'none', 'FontSize', 10);
        else
            title(ax, lbl, 'Interpreter', 'none', 'FontSize', 9);
        end
        if c == 1
            ylabel(ax, srcId, 'Interpreter', 'none', 'FontWeight', 'bold', 'FontSize', 9);
        end
    end
end

outPng = fullfile(outDir, 'visual_comparisons.png');
exportgraphics(fig, outPng, 'Resolution', 150);
close(fig);
fprintf('Saved visual comparisons to %s\n', outPng);
end
