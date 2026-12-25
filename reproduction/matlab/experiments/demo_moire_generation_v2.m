
function results = ...
    demo_moire_generation_v2(filePath)

    % DEMO_MOIRE_GENERATION_V2
    % Visualizes eight degradation models
    % at three severity levels.

    if nargin < 1 || isempty(filePath)
        filePath = which('peppers.png');
    end

    I = load_image(filePath);

    M = size(I,1);
    N = size(I,2);

    if min(M,N)<256
        error('Image must be at least 256x256.');
    end

    row = floor((M-256)/2)+1;
    col = floor((N-256)/2)+1;

    I = I(row:row+255,col:col+255,:);

    if size(I,3)==1
        I = repmat(I,[1 1 3]);
    end

    modes = [ ...
        "single","multi","spatial", ...
        "color","multiplicative", ...
        "offbin","localized","curved"];

    severities = [ ...
        "mild","moderate","severe"];

    previousRng = rng;
    cleanup = onCleanup(@()rng(previousRng));

    rng(42,'twister');

    count = numel(modes)*numel(severities);

    Model = strings(count,1);
    Severity = strings(count,1);

    MSE = zeros(count,1);
    PSNR = zeros(count,1);
    SSIM = zeros(count,1);

    PatternRMS = zeros(count,1);
    Clipping = zeros(count,1);

    % ==============================
    % Create figures
    % ==============================

    fig1 = figure( ...
        'Name','Moire V2: Images', ...
        'Color','white');

    t1 = tiledlayout(fig1,8,4, ...
        'TileSpacing','compact');

    fig2 = figure( ...
        'Name','Moire V2: Spectra', ...
        'Color','white');

    t2 = tiledlayout(fig2,8,3, ...
        'TileSpacing','compact');

    index = 0;

    for m = 1:numel(modes)

        mode = char(modes(m));

        % Keep geometry fixed across severity
        p0 = sample_moire_params_v2( ...
            mode,'moderate');

        % Preserve relative component strengths
        relativeA = p0.A/max(p0.A);

        ax = nexttile(t1);
        imshow(I,'Parent',ax);
        title(ax,[mode ' | Clean']);

        for s = 1:numel(severities)

            index = index+1;

            severity = char(severities(s));

            p = p0;

            switch severity
                case 'mild'
                    amplitude = 0.035;
                case 'moderate'
                    amplitude = 0.09;
                case 'severe'
                    amplitude = 0.18;
            end

            p.A = amplitude*relativeA;

            if strcmp(mode,'multi')
                p.A = p.A/numel(p.A);
            end

            p.Severity = severity;

            [G,~,meta] = ...
                generate_moire_v2(I,mode,p);

            Model(index) = string(mode);
            Severity(index) = string(severity);

            MSE(index) = custom_mse(I,G);

            PSNR(index) = custom_psnr(I,G);

            SSIM(index) = custom_ssim(I,G);

            PatternRMS(index) = ...
                meta.PatternRMS;

            Clipping(index) = ...
                100*meta.ClippingRatio;

            ax = nexttile(t1);

            imshow(G,'Parent',ax);

            title(ax,sprintf( ...
                '%s | %.2f dB', ...
                severity,PSNR(index)));

            % Frequency analysis
            [F,~] = custom_image_fft(G);

            Fs = custom_fftshift2(F);

            L = custom_log_magnitude(Fs);

            ax = nexttile(t2);

            imagesc(ax,mean(L,3),[0 11]);

            axis(ax,'image','off');

            colormap(ax,gray(256));

            title(ax,[mode ' | ' severity]);

        end

    end

    results = table( ...
        Model,Severity,MSE,PSNR,SSIM, ...
        PatternRMS,Clipping);

    disp(results);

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
        resultDir,'moire_generation_v2.csv'));

    exportgraphics(fig1,fullfile( ...
        figureDir,'moire_v2_images.png'), ...
        'Resolution',200);

    exportgraphics(fig2,fullfile( ...
        figureDir,'moire_v2_spectra.png'), ...
        'Resolution',200);

end
