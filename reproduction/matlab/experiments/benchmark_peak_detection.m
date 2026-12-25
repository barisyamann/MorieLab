
function [results,summary] = ...
    benchmark_peak_detection(datasetDir,params)

    % BENCHMARK_PEAK_DETECTION
    % Evaluates blind frequency detection.

    if nargin < 1
        datasetDir = 'data/synthetic';
    end

    if nargin < 2
        params = adaptive_default_params();
    end

    path = fullfile(datasetDir,'metadata.csv');

    opts = detectImportOptions(path);
    opts = setvartype(opts,'ID','string');

    metadata = readtable(path,opts);

    rows = struct([]);

    index = 0;

    for i = 1:height(metadata)

        mode = string(metadata.Model(i));

        if ~ismember(mode, ...
            ["single","multi","color"])

            continue;
        end

        id = sprintf('%06d', ...
            str2double(metadata.ID(i)));

        G = load_image(fullfile( ...
            datasetDir,'corrupted', ...
            [id '.png']));

        % Blind detection: no metadata parameters
        [F,~] = custom_image_fft(G);

        Fs = custom_fftshift2(F);

        C = size(G,3);

        predictions = cell(C,1);

        for c = 1:C

            predictions{c} = ...
                detect_moire_peaks( ...
                Fs(:,:,c),params);

        end

        % Read ground truth only after detection
        data = load(fullfile( ...
            datasetDir,'patterns', ...
            [id '.mat']),'p');

        p = data.p;

        M = size(G,1);
        N = size(G,2);

        Mp = size(Fs,1);
        Np = size(Fs,2);

        for c = 1:C

            peaks = predictions{c};

            if isempty(peaks)

                detected = zeros(0,2);

            else

                detected = [ ...
                    [peaks.FrequencyX].', ...
                    [peaks.FrequencyY].'];

            end

            if mode == "color"

                truth = [
                    p.u(c)/N, p.v(c)/M
                ];

            else

                truth = [
                    p.u(:)/N, p.v(:)/M
                ];

            end

            % Remove duplicate conjugate pairs
            truth = unique_frequency_pairs(truth);

            e = evaluate_peak_detection( ...
                detected,truth,Mp,Np,2);

            index = index+1;

            rows(index).ID = string(id);
            rows(index).Model = mode;
            rows(index).Channel = c;

            rows(index).TP = e.TruePositive;
            rows(index).FP = e.FalsePositive;
            rows(index).FN = e.FalseNegative;

            rows(index).Precision = e.Precision;
            rows(index).Recall = e.Recall;
            rows(index).F1 = e.F1;

            rows(index).LocalizationError = ...
                e.MeanLocalizationError;

            rows(index).LocalizationErrorSum = ...
                sum(e.MatchedDistances);

        end

        fprintf('[%d/%d] %s | %s\n', ...
            i,height(metadata),id,char(mode));

    end

    if isempty(rows)
        error('No eligible images found.');
    end

    results = struct2table(rows);

    % Micro-averaged detection statistics
    [group,Model] = findgroups(results.Model);

    TP = splitapply(@sum,results.TP,group);
    FP = splitapply(@sum,results.FP,group);
    FN = splitapply(@sum,results.FN,group);

    Precision = TP./(TP+FP);
    Recall = TP./(TP+FN);

    F1 = 2*TP./(2*TP+FP+FN);

    errorSum = splitapply( ...
        @sum,results.LocalizationErrorSum,group);

    MeanLocalizationError = errorSum./TP;

    summary = table(Model,TP,FP,FN, ...
        Precision,Recall,F1, ...
        MeanLocalizationError);

    % Overall micro-average
    totalTP = sum(TP);
    totalFP = sum(FP);
    totalFN = sum(FN);

    fprintf('\nOverall precision: %.4f\n', ...
        totalTP/(totalTP+totalFP));

    fprintf('Overall recall: %.4f\n', ...
        totalTP/(totalTP+totalFN));

    fprintf('Overall F1: %.4f\n', ...
        2*totalTP/(2*totalTP+totalFP+totalFN));

    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    resultDir = fullfile( ...
        projectRoot,'outputs','results');
    resultDir = create_experiment_directory(resultDir,mfilename);

    if ~isfolder(resultDir)
        mkdir(resultDir);
    end

    writetable(results,fullfile( ...
        resultDir,'peak_detection_v1.csv'));

    writetable(summary,fullfile( ...
        resultDir,'peak_detection_summary_v1.csv'));

    disp(summary);

end


function output = unique_frequency_pairs(input)

    output = zeros(0,2);

    for i = 1:size(input,1)

        p = mod(input(i,:)+0.5,1)-0.5;

        duplicate = false;

        for j = 1:size(output,1)

            direct = mod( ...
                p-output(j,:)+0.5,1)-0.5;

            conjugate = mod( ...
                p+output(j,:)+0.5,1)-0.5;

            if min(norm(direct), ...
                   norm(conjugate)) < 1e-10

                duplicate = true;
                break;

            end

        end

        if ~duplicate
            output(end+1,:) = p;
        end

    end

end
