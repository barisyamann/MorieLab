
function results = demo_moire_generation(filePath)
    % DEMO_MOIRE_GENERATION
    % Compares five synthetic Moire models.

    if nargin < 1 || isempty(filePath)

        [file, folder] = uigetfile( ...
            {'*.png;*.jpg;*.jpeg;*.tif;*.bmp', ...
             'Image Files'}, ...
            'Select a clean image');

        if isequal(file, 0)
            results = [];
            return;
        end

        filePath = fullfile(folder, file);

    end

    oldRng = rng;
    cleanup = onCleanup(@() rng(oldRng));

    rng(42);

    I = load_image(filePath);

    % Center crop
    H = size(I, 1);
    W = size(I, 2);

    cropH = min(H, 256);
    cropW = min(W, 256);

    row = floor((H-cropH)/2) + 1;
    col = floor((W-cropW)/2) + 1;

    I = I(row:row+cropH-1, ...
          col:col+cropW-1, :);

    % Convert grayscale to RGB
    if size(I, 3) == 1
        I = repmat(I, [1 1 3]);
    end

    modes = {
        'single'
        'multi'
        'spatial'
        'color'
        'multiplicative'
    };

    count = numel(modes);

    mseValues = zeros(count, 1);
    psnrValues = zeros(count, 1);
    clippingValues = zeros(count, 1);

    fig = figure( ...
        'Name', 'Moire Generation Lab', ...
        'Color', 'white', ...
        'Position', [50 50 1200 1000]);

    tiledlayout(count, 4, ...
        'TileSpacing', 'compact');

    fprintf('\n====================================\n');
    fprintf('       MOIRE GENERATION LAB\n');
    fprintf('====================================\n\n');

    for k = 1:count

        mode = modes{k};

        p = sample_moire_params(mode);

        [G, pattern, meta] = ...
            generate_moire(I, mode, p);

        % Custom Fourier transform
        [F, ~] = custom_image_fft(G);

        Fs = custom_fftshift2(F);

        L = custom_log_magnitude(Fs);

        % Quality metrics
        mseValues(k) = meta.MSE;

        if meta.MSE == 0
            psnrValues(k) = Inf;
        else
            psnrValues(k) = ...
                10*log10(1/meta.MSE);
        end

        clippingValues(k) = ...
            100*meta.ClippingRatio;

        % Clean image
        nexttile;
        imshow(I);
        title([mode, ' - Clean']);

        % Degradation pattern
        ax = nexttile;

        limit = max(abs(pattern(:)));
        limit = max(limit, eps);

        imagesc(pattern(:,:,1), ...
            [-limit limit]);

        axis image off;
        colormap(ax, gray(256));

        title('Pattern - Channel 1');

        % Corrupted image
        nexttile;
        imshow(G);

        title(sprintf('MSE: %.5f', ...
            meta.MSE));

        % Fourier spectrum
        ax = nexttile;

        imagesc(L(:,:,1));

        axis image off;
        colormap(ax, gray(256));

        title('Log Spectrum - Channel 1');

    end

    results = table( ...
        modes, ...
        mseValues, ...
        psnrValues, ...
        clippingValues, ...
        'VariableNames', { ...
        'Model', ...
        'MSE', ...
        'PSNR_dB', ...
        'Clipping_Percent'});

    disp(results);

    sgtitle('MoireLab - Synthetic Degradation Models');

    % Project root
    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    figureDir = fullfile( ...
        projectRoot, 'outputs', 'figures');
    figureDir = create_experiment_directory(figureDir,mfilename);

    resultDir = fullfile( ...
        projectRoot, 'outputs', 'results');
    resultDir = create_experiment_directory(resultDir,mfilename);

    if ~exist(figureDir, 'dir')
        mkdir(figureDir);
    end

    if ~exist(resultDir, 'dir')
        mkdir(resultDir);
    end

    % Export results
    exportgraphics(fig, ...
        fullfile(figureDir, ...
        'moire_generation.png'), ...
        'Resolution', 200);

    writetable(results, ...
        fullfile(resultDir, ...
        'moire_generation.csv'));

end
