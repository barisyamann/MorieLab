
function results = ...
    demo_adaptive_filtering(filePath,mode)

    % DEMO_ADAPTIVE_FILTERING
    % Visualizes adaptive Moire detection
    % and compares Gaussian/Butterworth masks.

    if nargin < 1 || isempty(filePath)
        filePath = which('peppers.png');
    end

    if nargin < 2
        mode = 'single';
    end

    I = load_image(filePath);

    % Center crop
    M = size(I,1);
    N = size(I,2);

    cropM = min(M,256);
    cropN = min(N,256);

    row = floor((M-cropM)/2)+1;
    col = floor((N-cropN)/2)+1;

    I = I(row:row+cropM-1, ...
          col:col+cropN-1,:);

    if strcmpi(mode,'color') && ...
       size(I,3) == 1

        I = repmat(I,[1 1 3]);

    end

    % Reproducible synthetic degradation
    oldRng = rng;
    cleanup = onCleanup(@() rng(oldRng));

    rng(42);

    p = sample_moire_params(mode);

    [G,~,~] = generate_moire(I,mode,p);

    params = adaptive_default_params();

    % Gaussian adaptive filter
    params.family = 'gaussian';

    [RG,detailsG] = ...
        adaptive_moire_filter(G,params);

    % Butterworth adaptive filter
    params.family = 'butterworth';

    [RB,detailsB] = ...
        adaptive_moire_filter(G,params);

    % Compare metrics
    Method = [
        "Corrupted"
        "Adaptive Gaussian"
        "Adaptive Butterworth"
    ];

    MSE = [
        custom_mse(I,G)
        custom_mse(I,RG)
        custom_mse(I,RB)
    ];

    PSNR = [
        custom_psnr(I,G)
        custom_psnr(I,RG)
        custom_psnr(I,RB)
    ];

    SSIM = [
        custom_ssim(I,G)
        custom_ssim(I,RG)
        custom_ssim(I,RB)
    ];

    Time_ms = [
        0
        detailsG.ExecutionTime*1000
        detailsB.ExecutionTime*1000
    ];

    PeakPairs = [
        NaN
        sum(detailsG.PeakCount)
        sum(detailsB.PeakCount)
    ];

    results = table( ...
        Method,MSE,PSNR,SSIM, ...
        Time_ms,PeakPairs);

    fprintf('\n==============================\n');
    fprintf(' ADAPTIVE FILTERING RESULTS\n');
    fprintf('==============================\n');

    fprintf('Moire model: %s\n\n',mode);

    disp(results);

    % Image comparison
    fig1 = figure( ...
        'Name','Adaptive Restoration', ...
        'Color','white');

    t = tiledlayout(fig1,2,2);

    ax = nexttile(t);
    imshow(I,'Parent',ax);
    title(ax,'Clean Image');

    ax = nexttile(t);
    imshow(G,'Parent',ax);
    title(ax,sprintf( ...
        'Corrupted | %.2f dB',PSNR(1)));

    ax = nexttile(t);
    imshow(RG,'Parent',ax);
    title(ax,sprintf( ...
        'Adaptive Gaussian | %.2f dB',PSNR(2)));

    ax = nexttile(t);
    imshow(RB,'Parent',ax);
    title(ax,sprintf( ...
        'Adaptive Butterworth | %.2f dB',PSNR(3)));

    % Spectral analysis
    channel = 1;

    analysis = detailsB.Analysis{channel};

    peaks = detailsB.Peaks{channel};

    fig2 = figure( ...
        'Name','Adaptive Detection Lab', ...
        'Color','white');

    t = tiledlayout(fig2,2,3);

    ax = nexttile(t);
    imagesc(ax,analysis.LogMagnitude);
    axis(ax,'image','off');
    title(ax,'Log Magnitude');

    ax = nexttile(t);
    imagesc(ax,analysis.Background);
    axis(ax,'image','off');
    title(ax,'Background');

    ax = nexttile(t);
    imagesc(ax,analysis.Residual);
    axis(ax,'image','off');
    title(ax,'Spectral Residual');

    ax = nexttile(t);
    imagesc(ax,analysis.LogMagnitude);
    axis(ax,'image','off');
    hold(ax,'on');

    for k = 1:numel(peaks)

        plot(ax, ...
            peaks(k).Column, ...
            peaks(k).Row, ...
            'ro','MarkerSize',10, ...
            'LineWidth',1.5);

        plot(ax, ...
            peaks(k).SymmetricColumn, ...
            peaks(k).SymmetricRow, ...
            'go','MarkerSize',10, ...
            'LineWidth',1.5);

    end

    title(ax,sprintf( ...
        'Detected Pairs: %d',numel(peaks)));

    ax = nexttile(t);
    imagesc(ax, ...
        detailsB.Mask(:,:,channel),[0 1]);

    axis(ax,'image','off');
    title(ax,'Adaptive Mask');

    ax = nexttile(t);
    imagesc(ax,custom_log_magnitude( ...
        detailsB.FilteredSpectrum(:,:,channel)));

    axis(ax,'image','off');
    title(ax,'Filtered Spectrum');

    colormap(fig2,gray(256));

    % Print detection details
    for c = 1:numel(detailsB.Peaks)

        fprintf('\nChannel %d\n',c);

        fprintf('Threshold: %.6f\n', ...
            detailsB.Analysis{c}.Threshold);

        if isempty(detailsB.Peaks{c})

            fprintf('No suspicious peaks.\n');

        else

            disp(struct2table(detailsB.Peaks{c}, ...
                'DimensionNames', {'PeakIndex', 'Variables'}));

        end

    end

    % Export
    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    resultDir = fullfile( ...
        projectRoot,'outputs','results');
    resultDir = create_experiment_directory(resultDir,mfilename);

    figureDir = fullfile( ...
        projectRoot,'outputs','figures');
    figureDir = create_experiment_directory(figureDir,mfilename);

    if ~isfolder(resultDir)
        mkdir(resultDir);
    end

    if ~isfolder(figureDir)
        mkdir(figureDir);
    end

    writetable(results,fullfile( ...
        resultDir, ...
        ['adaptive_' mode '.csv']));

    exportgraphics(fig1,fullfile( ...
        figureDir, ...
        ['adaptive_restoration_' mode '.png']), ...
        'Resolution',200);

    exportgraphics(fig2,fullfile( ...
        figureDir, ...
        ['adaptive_detection_' mode '.png']), ...
        'Resolution',200);

end
