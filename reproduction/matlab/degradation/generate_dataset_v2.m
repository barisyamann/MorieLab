
function [metadata,manifest] = ...
    generate_dataset_v2( ...
        inputDir,outputDir,samplesPerLevel,manifest,seed)

    % GENERATE_DATASET_V2
    % Source-separated synthetic Moire dataset.

    if nargin < 3
        samplesPerLevel = 1;
    end

    validateattributes(samplesPerLevel, ...
        {'numeric'}, ...
        {'scalar','integer','positive'});

    % Prevent accidental overwrite
    if isfolder(outputDir)

        entries = dir(outputDir);

        names = {entries.name};

        names = names(~ismember( ...
            names,{'.','..'}));

        if ~isempty(names)
            error('Output directory is not empty.');
        end

    end

    % ==============================
    % 1. Source split
    % ==============================

    if nargin < 5, seed = 42; end
    if nargin < 4 || isempty(manifest)
        manifest = split_source_images(inputDir,[0.70 0.15 0.15],seed);
    end

    % Validate all source dimensions first
    for i = 1:height(manifest)

        I = load_image( ...
            char(manifest.Source_Path(i)));

        if size(I,1)<256 || size(I,2)<256

            error('Source image too small: %s', ...
                char(manifest.Source_Image(i)));

        end

    end

    % ==============================
    % 2. Dataset configuration
    % ==============================

    modes = [ ...
        "single","multi","spatial", ...
        "color","multiplicative", ...
        "offbin","localized","curved"];

    severities = [ ...
        "mild","moderate","severe"];

    splits = ["train","validation","test"];

    if ~isfolder(outputDir)
        mkdir(outputDir);
    end

    for s = 1:numel(splits)

        splitDir = fullfile( ...
            outputDir,char(splits(s)));

        mkdir(splitDir);
        mkdir(fullfile(splitDir,'clean'));
        mkdir(fullfile(splitDir,'corrupted'));
        mkdir(fullfile(splitDir,'patterns'));

    end

    % ==============================
    % 3. Reproducibility
    % ==============================

    previousRng = rng;
    cleanup = onCleanup(@()rng(previousRng));

    rng(seed,'twister');

    total = height(manifest)* ...
        numel(modes)*numel(severities) ...
        *samplesPerLevel;

    rows = struct([]);

    index = 0;

    % ==============================
    % 4. Generate examples
    % ==============================

    for i = 1:height(manifest)

        sourcePath = char( ...
            manifest.Source_Path(i));

        I = load_image(sourcePath);

        % Use exact 256x256 center crop
        M = size(I,1);
        N = size(I,2);

        row = floor((M-256)/2)+1;
        col = floor((N-256)/2)+1;

        I = I(row:row+255,col:col+255,:);

        % Standardize to RGB
        if size(I,3)==1
            I = repmat(I,[1 1 3]);
        end

        % Match saved PNG precision
        I = round(I*255)/255;

        splitName = manifest.Split(i);

        splitDir = fullfile( ...
            outputDir,char(splitName));

        for m = 1:numel(modes)

            mode = char(modes(m));

            for s = 1:numel(severities)

                severity = char(severities(s));

                for k = 1:samplesPerLevel

                    index = index+1;

                    p = sample_moire_params_v2( ...
                        mode,severity);

                    [G,pattern,meta] = ...
                        generate_moire_v2(I,mode,p);

                    % Quantize restored input
                    G = round(G*255)/255;

                    effectiveNoise = G-I;

                    id = sprintf('%06d',index);

                    filename = [id '.png'];

                    imwrite(uint8(round(I*255)), ...
                        fullfile(splitDir, ...
                        'clean',filename));

                    imwrite(uint8(round(G*255)), ...
                        fullfile(splitDir, ...
                        'corrupted',filename));

                    % Recalculate metrics after
                    % PNG quantization
                    meta.MSE = custom_mse(I,G);

                    meta.PSNR = custom_psnr(I,G);

                    meta.EffectiveNoiseMSE = ...
                        meta.MSE;

                    meta.EffectiveNoiseRMS = ...
                        sqrt(meta.MSE);

                    meta.Severity = severity;

                    save(fullfile(splitDir, ...
                        'patterns',[id '.mat']), ...
                        'pattern','effectiveNoise', ...
                        'p','meta');

                    % ==================
                    % 5. Metadata
                    % ==================

                    rows(index).ID = string(id);

                    rows(index).SourceID = ...
                        manifest.SourceID(i);

                    rows(index).Source_Image = ...
                        manifest.Source_Image(i);

                    rows(index).Split = splitName;

                    rows(index).Model = string(mode);

                    rows(index).Severity = ...
                        string(severity);

                    rows(index).Parameters_JSON = ...
                        string(jsonencode(p));

                    rows(index).Height = size(I,1);
                    rows(index).Width = size(I,2);

                    rows(index).MSE = meta.MSE;

                    rows(index).PSNR_dB = ...
                        meta.PSNR;

                    rows(index).Clipping_Ratio = ...
                        meta.ClippingRatio;

                    rows(index).Pattern_RMS = ...
                        meta.PatternRMS;

                end

            end

        end

        fprintf('[%d/%d] %s | %s | %d/%d\n', ...
            i,height(manifest), ...
            char(manifest.Source_Image(i)), ...
            char(splitName),index,total);

    end

    % ==============================
    % 6. Export manifests
    % ==============================

    metadata = struct2table(rows);

    writetable(manifest,fullfile( ...
        outputDir,'source_manifest.csv'));

    writetable(metadata,fullfile( ...
        outputDir,'metadata.csv'));

    % Each split receives its own metadata
    for s = 1:numel(splits)

        selected = ...
            metadata.Split==splits(s);

        splitMetadata = metadata(selected,:);

        splitDir = fullfile( ...
            outputDir,char(splits(s)));

        writetable(splitMetadata,fullfile( ...
            splitDir,'metadata.csv'));

    end

    % ==============================
    % 7. Dataset summary
    % ==============================

    summary = groupsummary(metadata, ...
        {'Split','Model','Severity'}, ...
        'mean', ...
        {'MSE','PSNR_dB','Clipping_Ratio'});

    writetable(summary,fullfile( ...
        outputDir,'dataset_summary.csv'));

    fprintf('\nSynthetic dataset completed.\n');

    fprintf('Total pairs: %d\n',height(metadata));

    for s = 1:numel(splits)

        fprintf('%s: %d pairs\n', ...
            char(splits(s)), ...
            sum(metadata.Split==splits(s)));

    end

end
