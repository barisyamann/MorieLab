
function analysis = demo_image_analysis(filePath, maxSide)
    % DEMO_IMAGE_ANALYSIS
    % Analyzes real grayscale or RGB images.
    %
    % Default: center crop to at most 256x256.
    % Use maxSide = Inf for full-size analysis.

    if nargin < 1 || isempty(filePath)

        [file, folder] = uigetfile( ...
            {'*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp', ...
             'Image Files'}, ...
            'Select an image');

        if isequal(file, 0)
            analysis = [];
            return;
        end

        filePath = fullfile(folder, file);

    end

    if nargin < 2
        maxSide = 256;
    end

    I = load_image(filePath);

    sourceSize = size(I);

    % Center crop for initial experiments
    M = size(I, 1);
    N = size(I, 2);

    cropM = min(M, maxSide);
    cropN = min(N, maxSide);

    startRow = floor((M-cropM)/2) + 1;
    startCol = floor((N-cropN)/2) + 1;

    I = I( ...
        startRow:startRow+cropM-1, ...
        startCol:startCol+cropN-1, :);

    % Perform Fourier analysis
    analysis = analyze_image(I);

    C = size(I, 3);

    fprintf('\n====================================\n');
    fprintf('       FOURIER ANALYSIS LAB\n');
    fprintf('====================================\n');

    fprintf('Source dimensions:\n');
    disp(sourceSize);

    fprintf('Analyzed dimensions:\n');
    disp(analysis.OriginalSize);

    fprintf('Padded dimensions:\n');
    disp(analysis.PaddedSize);

    fprintf('Channels: %d\n', C);

    fprintf('Forward FFT: %.3f ms\n', ...
        analysis.ForwardTime*1000);

    fprintf('Inverse FFT: %.3f ms\n', ...
        analysis.InverseTime*1000);

    fprintf('Reconstruction MSE: %.12e\n', ...
        analysis.MSE);

    fprintf('Maximum error: %.12e\n', ...
        analysis.MaxError);

    fprintf('Imaginary residual: %.12e\n', ...
        analysis.ImaginaryResidual);

    % Main analysis figure
    fig = figure( ...
        'Name', 'MoireLab - Image Analysis', ...
        'Color', 'white');

    tiledlayout(2,3);

    ax = nexttile;
    imshow(I);
    title('Analyzed Image');

    ax = nexttile;
    imagesc(analysis.Magnitude(:,:,1));
    axis image;
    colormap(ax, gray(256));
    colorbar;
    title('Magnitude - Channel 1');

    ax = nexttile;
    imagesc(analysis.LogMagnitude(:,:,1));
    axis image;
    colormap(ax, gray(256));
    colorbar;
    title('Log Magnitude - Channel 1');

    ax = nexttile;
    P = analysis.Phase(:,:,1);
    h = imagesc(P, [-pi pi]);
    set(h, 'AlphaData', ~isnan(P));
    axis image;
    colormap(ax, hsv(256));
    colorbar;
    title('Phase - Channel 1');

    ax = nexttile;
    restored = min(max( ...
        real(analysis.Reconstructed), 0), 1);
    imshow(restored);
    title('Reconstructed Image');

    ax = nexttile;
    imagesc(max(analysis.ErrorMap, [], 3));
    axis image;
    colormap(ax, parula(256));
    colorbar;
    title('Reconstruction Error');

    sgtitle('MoireLab - Fourier Analysis');

    % RGB channel comparison
    if C == 3

        figure( ...
            'Name', 'RGB Fourier Analysis', ...
            'Color', 'white');

        tiledlayout(3,3);

        channelNames = {'Red', 'Green', 'Blue'};

        for c = 1:3

            ax = nexttile;
            imagesc(I(:,:,c), [0 1]);
            axis image;
            colormap(ax, gray(256));
            title([channelNames{c}, ' Channel']);

            ax = nexttile;
            imagesc(analysis.LogMagnitude(:,:,c));
            axis image;
            colormap(ax, gray(256));
            title([channelNames{c}, ' Spectrum']);

            ax = nexttile;
            P = analysis.Phase(:,:,c);
            h = imagesc(P, [-pi pi]);
            set(h, 'AlphaData', ~isnan(P));
            axis image;
            colormap(ax, hsv(256));
            title([channelNames{c}, ' Phase']);

        end

        sgtitle('RGB Channel Fourier Analysis');

    end

    % Interactive frequency inspection
    figInspect = figure( ...
        'Name', 'Frequency Inspector', ...
        'Color', 'white');

    ax = axes(figInspect);

    imagesc(ax, analysis.LogMagnitude(:,:,1));

    axis(ax, 'image');
    colormap(ax, gray(256));
    colorbar(ax);

    title(ax, 'Select a frequency peak');

    xlabel(ax, 'Column Index');
    ylabel(ax, 'Row Index');

    fprintf('\nSelect a point on the spectrum.\n');
    fprintf('Press Enter to finish inspection.\n');

    while isgraphics(figInspect)

        figure(figInspect);

        [col, row] = ginput(1);

        if isempty(row)
            break;
        end

        row = round(row);
        col = round(col);

        if row < 1 || ...
           row > size(analysis.Spectrum, 1) || ...
           col < 1 || ...
           col > size(analysis.Spectrum, 2)

            continue;

        end

        info = inspect_frequency( ...
            analysis.ShiftedSpectrum, ...
            row, col, 1);

        disp(info);

        hold(ax, 'on');

        plot(ax, col, row, 'ro', ...
            'MarkerSize', 10, ...
            'LineWidth', 1.5);

        plot(ax, ...
            info.SymmetricColumn, ...
            info.SymmetricRow, ...
            'go', ...
            'MarkerSize', 10, ...
            'LineWidth', 1.5);

    end

end
