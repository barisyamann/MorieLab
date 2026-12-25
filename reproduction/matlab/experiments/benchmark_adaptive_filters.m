
function [results,summary] = ...
    benchmark_adaptive_filters(datasetDir)

    % BENCHMARK_ADAPTIVE_FILTERS
    % Evaluates blind adaptive restoration.

    if nargin < 1
        datasetDir = 'data/synthetic';
    end

    metadataPath = fullfile( ...
        datasetDir,'metadata.csv');

    if ~isfile(metadataPath)
        error('Dataset metadata not found.');
    end

    opts = detectImportOptions(metadataPath);

    opts = setvartype(opts,'ID','string');

    opts.SelectedVariableNames = ...
        {'ID','Model'};

    metadata = readtable(metadataPath,opts);

    families = {
        'gaussian'
        'butterworth'
    };

    rows = height(metadata)*numel(families);

    ID = strings(rows,1);
    Model = strings(rows,1);
    Family = strings(rows,1);

    BeforeMSE = zeros(rows,1);
    AfterMSE = zeros(rows,1);

    BeforePSNR = zeros(rows,1);
    AfterPSNR = zeros(rows,1);

    BeforeSSIM = zeros(rows,1);
    AfterSSIM = zeros(rows,1);

    DeltaPSNR = zeros(rows,1);
    DeltaSSIM = zeros(rows,1);

    Time_ms = zeros(rows,1);
    Detection_ms = zeros(rows,1);

    PeakPairs = zeros(rows,1);

    Improved = false(rows,1);

    params = adaptive_default_params();

    index = 0;

    for i = 1:height(metadata)

        id = sprintf('%06d', ...
            str2double(metadata.ID(i)));

        % Load corrupted image
        G = load_image(fullfile( ...
            datasetDir,'corrupted', ...
            [id '.png']));

        % Restoration without ground truth
        for f = 1:numel(families)

            index = index+1;

            params.family = families{f};

            [R,details] = ...
                adaptive_moire_filter(G,params);

            % Ground truth used only
            % after restoration for evaluation.
            I = load_image(fullfile( ...
                datasetDir,'clean', ...
                [id '.png']));

            ID(index) = string(id);

            Model(index) = ...
                string(metadata.Model(i));

            Family(index) = ...
                string(families{f});

            BeforeMSE(index) = ...
                custom_mse(I,G);

            AfterMSE(index) = ...
                custom_mse(I,R);

            BeforePSNR(index) = ...
                custom_psnr(I,G);

            AfterPSNR(index) = ...
                custom_psnr(I,R);

            BeforeSSIM(index) = ...
                custom_ssim(I,G);

            AfterSSIM(index) = ...
                custom_ssim(I,R);

            DeltaPSNR(index) = ...
                psnr_change(BeforePSNR(index),AfterPSNR(index));

            DeltaSSIM(index) = ...
                AfterSSIM(index)- ...
                BeforeSSIM(index);

            Time_ms(index) = ...
                details.ExecutionTime*1000;

            Detection_ms(index) = ...
                details.DetectionTime*1000;

            PeakPairs(index) = ...
                sum(details.PeakCount);

            Improved(index) = ...
                DeltaPSNR(index) > 1e-3;

        end

        fprintf('[%d/%d] %s | %s\n', ...
            i,height(metadata), ...
            id,char(string(metadata.Model(i))));

    end

    results = table( ...
        ID,Model,Family, ...
        BeforeMSE,AfterMSE, ...
        BeforePSNR,AfterPSNR, ...
        BeforeSSIM,AfterSSIM, ...
        DeltaPSNR,DeltaSSIM, ...
        Time_ms,Detection_ms, ...
        PeakPairs,Improved);

    summary = groupsummary( ...
        results, ...
        {'Model','Family'}, ...
        'mean', ...
        {'BeforeMSE','AfterMSE', ...
         'BeforePSNR','AfterPSNR', ...
         'BeforeSSIM','AfterSSIM', ...
         'DeltaPSNR','DeltaSSIM', ...
         'Time_ms','Detection_ms', ...
         'PeakPairs'});

    summary = sortrows( ...
        summary,'mean_DeltaPSNR','descend');

    % Overall success rate
    fprintf('\nOverall improvement rates:\n');

    for f = 1:numel(families)

        selected = results.Family == ...
            string(families{f});

        rate = 100*mean( ...
            results.Improved(selected));

        fprintf('%s: %.2f%%\n', ...
            families{f},rate);

    end

    % Export
    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    resultDir = fullfile( ...
        projectRoot,'outputs','results');
    resultDir = create_experiment_directory(resultDir,mfilename);

    if ~isfolder(resultDir)
        mkdir(resultDir);
    end

    writetable(results,fullfile( ...
        resultDir,'adaptive_benchmark.csv'));

    writetable(summary,fullfile( ...
        resultDir,'adaptive_summary.csv'));

    fprintf('\nAdaptive benchmark completed.\n');

    fprintf('Total experiments: %d\n', ...
        height(results));

    disp(summary);

end
