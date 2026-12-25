
function results = demo_classical_filtering(filePath)
    % DEMO_CLASSICAL_FILTERING
    % Compares 15 classical frequency filters.

    if nargin < 1 || isempty(filePath)
        filePath = which('peppers.png');
    end

    if isempty(filePath)
        error('Source image not found.');
    end

    I = load_image(filePath);

    % Center crop
    M = size(I,1);
    N = size(I,2);

    H0 = min(M,256);
    W0 = min(N,256);

    row = floor((M-H0)/2)+1;
    col = floor((N-W0)/2)+1;

    I = I(row:row+H0-1, ...
          col:col+W0-1,:);

    % Controlled Moire
    p.A = 0.15;
    p.u = 16;
    p.v = 12;
    p.phase = 0;
    p.chirpX = 0;
    p.chirpY = 0;

    [G,~,meta] = generate_moire( ...
        I,'single',p);

    % Padded spectrum dimensions
    Mp = 2^nextpow2(size(I,1));
    Np = 2^nextpow2(size(I,2));

    fx = p.u/size(I,2);
    fy = p.v/size(I,1);

    radial = hypot(fx,fy);

    params.cutoff = radial*0.8;
    params.lowCutoff = radial*0.8;
    params.highCutoff = radial*1.2;

    params.centers = [fx fy];
    params.radius = 2/min(Mp,Np);

    params.order = 2;
    params.preserveDC = true;

    families = {
        'ideal'
        'gaussian'
        'butterworth'
    };

    types = {
        'lowpass'
        'highpass'
        'bandpass'
        'bandstop'
        'notchreject'
    };

    count = numel(types)*numel(families);

    Family = cell(count,1);
    Filter = cell(count,1);

    MSE = zeros(count,1);
    PSNR = zeros(count,1);
    SSIM = zeros(count,1);
    Time_ms = zeros(count,1);

    Candidate = false(count,1);

    % Input figure
    figInput = figure( ...
        'Name','Classical Filtering Input', ...
        'Color','white');

    tInput = tiledlayout(figInput,1,3);

    ax = nexttile(tInput);
    imshow(I,'Parent',ax);
    title(ax,'Clean Image');

    ax = nexttile(tInput);
    imshow(G,'Parent',ax);
    title(ax,'Corrupted Image');

    [F,~] = custom_image_fft(G);
    Fs = custom_fftshift2(F);

    ax = nexttile(tInput);
    imagesc(ax,custom_log_magnitude(Fs(:,:,1)));
    axis(ax,'image','off');
    colormap(ax,gray(256));
    title(ax,'Corrupted Spectrum');

    % Output figures
    figOutput = figure( ...
        'Name','Classical Filter Outputs', ...
        'Color','white');

    tOutput = tiledlayout(figOutput,5,3, ...
        'TileSpacing','compact');

    figMasks = figure( ...
        'Name','Frequency Masks', ...
        'Color','white');

    tMasks = tiledlayout(figMasks,5,3, ...
        'TileSpacing','compact');

    index = 0;

    for t = 1:numel(types)

        for f = 1:numel(families)

            index = index+1;

            type = types{t};
            family = families{f};

            H = create_frequency_filter( ...
                Mp,Np,type,family,params);

            [R,details] = ...
                apply_frequency_filter(G,H);

            Family{index} = family;
            Filter{index} = type;

            MSE(index) = custom_mse(I,R);
            PSNR(index) = custom_psnr(I,R);
            SSIM(index) = custom_ssim(I,R);

            Time_ms(index) = ...
                details.ExecutionTime*1000;

            Candidate(index) = ...
                ismember(type, ...
                {'lowpass','bandstop','notchreject'});

            % Display output
            ax = nexttile(tOutput);

            if Candidate(index)

                imshow(R,'Parent',ax);

            else

                % Signed response for analysis
                imagesc(ax,custom_rgb2gray( ...
                    details.RawReconstruction));

                axis(ax,'image','off');
                colormap(ax,gray(256));

            end

            title(ax,sprintf( ...
                '%s %s | %.2f dB', ...
                family,type,PSNR(index)));

            % Display mask
            ax = nexttile(tMasks);

            imagesc(ax,H,[0 1]);
            axis(ax,'image','off');
            colormap(ax,gray(256));

            title(ax,[family ' ' type]);

        end
    end

    results = table( ...
        Family,Filter,MSE,PSNR,SSIM, ...
        Time_ms,Candidate);

    fprintf('\n==============================\n');
    fprintf(' CLASSICAL FILTERING RESULTS\n');
    fprintf('==============================\n');

    fprintf('Before MSE: %.8f\n',meta.MSE);

    fprintf('Before PSNR: %.4f dB\n', ...
        custom_psnr(I,G));

    fprintf('Before SSIM: %.6f\n\n', ...
        custom_ssim(I,G));

    disp(results);

    ranking = results(results.Candidate,:);

    ranking = sortrows( ...
        ranking,'PSNR','descend');

    fprintf('\nRestoration ranking:\n');
    disp(ranking);

    % Export results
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
        resultDir,'classical_filters.csv'));

    exportgraphics(figInput,fullfile( ...
        figureDir,'classical_input.png'), ...
        'Resolution',200);

    exportgraphics(figOutput,fullfile( ...
        figureDir,'classical_outputs.png'), ...
        'Resolution',200);

    exportgraphics(figMasks,fullfile( ...
        figureDir,'classical_masks.png'), ...
        'Resolution',200);

end
