
function results = generate_dataset( ...
    inputDir, outputDir, samplesPerModel)

    % GENERATE_DATASET
    % Creates paired synthetic Moire images.

    if nargin < 3
        samplesPerModel = 2;
    end

    validateattributes(samplesPerModel, ...
        {'numeric'}, ...
        {'scalar', 'integer', 'positive'});

    if ~isfolder(inputDir)
        error('Input directory does not exist.');
    end

    oldRng = rng;
    cleanup = onCleanup(@() rng(oldRng));

    rng(42);

    modes = {
        'single'
        'multi'
        'spatial'
        'color'
        'multiplicative'
    };

    extensions = {
        '*.png'
        '*.jpg'
        '*.jpeg'
        '*.tif'
        '*.tiff'
        '*.bmp'
    };

    files = struct([]);

    for k = 1:numel(extensions)

        currentFiles = dir(fullfile( ...
            inputDir, extensions{k}));

        files = [files; currentFiles(:)];

    end

    if isempty(files)
        error('No source images found.');
    end

    [~, order] = sort({files.name});
    files = files(order);

    % Output directories
    cleanDir = fullfile(outputDir, 'clean');

    corruptedDir = fullfile( ...
        outputDir, 'corrupted');

    patternDir = fullfile( ...
        outputDir, 'patterns');

    % Prevent accidental overwrite
    if isfolder(outputDir)

        existing = dir(outputDir);

        existing = existing(~ismember( ...
            {existing.name}, {'.', '..'}));

        if ~isempty(existing)
            error(['Output directory is not empty. ', ...
                'Choose a new output directory.']);
        end

    end

    mkdir(cleanDir);
    mkdir(corruptedDir);
    mkdir(patternDir);

    totalSamples = numel(files) * ...
        numel(modes) * samplesPerModel;

    IDs = cell(totalSamples, 1);
    Source = cell(totalSamples, 1);
    Model = cell(totalSamples, 1);
    Parameters = cell(totalSamples, 1);

    Heights = zeros(totalSamples, 1);
    Widths = zeros(totalSamples, 1);

    MSE = zeros(totalSamples, 1);
    PSNR = zeros(totalSamples, 1);
    Clipping = zeros(totalSamples, 1);

    index = 0;

    fprintf('\n====================================\n');
    fprintf('       MOIRE DATASET GENERATOR\n');
    fprintf('====================================\n\n');

    fprintf('Source images: %d\n', numel(files));
    fprintf('Expected pairs: %d\n\n', totalSamples);

    for f = 1:numel(files)

        filePath = fullfile( ...
            files(f).folder, files(f).name);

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

        if min(cropH, cropW) < 128
            error('Source image is too small: %s', ...
                files(f).name);
        end

        % Ensure RGB output
        if size(I, 3) == 1
            I = repmat(I, [1 1 3]);
        end

        % Quantize clean image
        I = round(255*I)/255;

        for m = 1:numel(modes)

            mode = modes{m};

            for s = 1:samplesPerModel

                index = index + 1;

                p = sample_moire_params(mode);

                [G, pattern, meta] = ...
                    generate_moire(I, mode, p);

                ID = sprintf('%06d', index);

                % Quantize corrupted image
                G = round(255*G)/255;

                % Save clean image
                imwrite(uint8(round(I*255)), ...
                    fullfile(cleanDir, ...
                    [ID, '.png']));

                % Save corrupted image
                imwrite(uint8(round(G*255)), ...
                    fullfile(corruptedDir, ...
                    [ID, '.png']));

                % Actual degradation after clipping
                % and quantization
                effectiveNoise = G - I;

                % Save mathematical pattern
                save(fullfile(patternDir, ...
                    [ID, '.mat']), ...
                    'pattern', ...
                    'effectiveNoise', ...
                    'p', 'meta');

                % Metadata
                IDs{index} = ID;
                Source{index} = files(f).name;
                Model{index} = mode;

                Parameters{index} = ...
                    jsonencode(p);

                Heights(index) = size(I, 1);
                Widths(index) = size(I, 2);

                MSE(index) = custom_mse(I, G);

                if MSE(index) == 0

                    PSNR(index) = Inf;

                else

                    PSNR(index) = ...
                        10*log10(1/MSE(index));

                end

                Clipping(index) = ...
                    meta.ClippingRatio;

                fprintf('[%d/%d] %s - %s\n', ...
                    index, totalSamples, ...
                    ID, mode);

            end

        end

    end

    results = table( ...
        IDs, Source, Model, Parameters, ...
        Heights, Widths, MSE, PSNR, Clipping, ...
        'VariableNames', { ...
        'ID', ...
        'Source_Image', ...
        'Model', ...
        'Parameters_JSON', ...
        'Height', ...
        'Width', ...
        'MSE', ...
        'PSNR_dB', ...
        'Clipping_Ratio'});

    writetable(results, ...
        fullfile(outputDir, 'metadata.csv'));

    fprintf('\nDataset generation completed.\n');

    fprintf('Generated pairs: %d\n', ...
        height(results));

    fprintf('Average MSE: %.8f\n', mean(MSE));

    fprintf('Average PSNR: %.4f dB\n', ...
        mean(PSNR));

    fprintf('Output: %s\n', outputDir);

end
