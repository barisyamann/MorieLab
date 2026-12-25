
function [summary,results,cleanResults] = ...
    sweep_adaptive_parameter( ...
        datasetDir,paramName,values,baseParams,options)

    % SWEEP_ADAPTIVE_PARAMETER
    % General one-parameter optimization engine.
    %
    % Uses validation images only.
    % Ground truth is used for evaluation,
    % not for adaptive filtering.

    if nargin < 4
        baseParams = adaptive_default_params();
    end

    if nargin < 5
        options = struct();
    end
    if ~isfield(options,'export'), options.export = true; end
    if ~isfield(options,'ids'), options.ids = []; end
    if ~isfield(options,'method'), options.method = 'iterative'; end

    paramName = char(paramName);

    if ~isfield(baseParams,paramName)
        error('Unknown parameter: %s',paramName);
    end

    validateattributes(values,{'numeric'}, ...
        {'vector','real','finite','nonempty'});

    values = unique(values(:),'stable');

    % ========================================
    % 1. Load validation metadata
    % ========================================

    metadataPath = fullfile( ...
        datasetDir,'metadata.csv');

    metadata = readtable(metadataPath, ...
        'Delimiter',',', ...
        'VariableNamingRule','preserve');

    required = { ...
        'ID','Model','Severity','SourceID','Split'};

    if ~all(ismember(required, ...
            metadata.Properties.VariableNames))

        error('Missing metadata columns.');

    end

    if any(string(metadata.Split)~="validation")

        error('Optimization requires validation data.');

    end

    if ~isempty(options.ids)
        metadata = metadata(ismember(str2double(string(metadata.ID)),options.ids),:);
    end
    count = height(metadata);

    if count == 0
        error('Validation dataset is empty.');
    end

    ids = compose("%06d", ...
        str2double(string(metadata.ID)));

    models = string(metadata.Model);
    severities = string(metadata.Severity);

    sources = string(metadata.SourceID);

    [uniqueSources,firstIndices] = ...
        unique(sources,'stable');

    sourceCount = numel(uniqueSources);

    % ========================================
    % 2. Cache image data
    % ========================================

    [cleanImages,corruptedImages,groundTruth,cleanSpectra,corruptedSpectra] = ...
        load_sweep_images(datasetDir,ids,models,firstIndices,options.method);
    eligible = ismember(models,["single","multi","color","offbin"]);

    % ========================================
    % 3. Preallocate outputs
    % ========================================

    nValues = numel(values);
    total = nValues*count;

    ParameterValue = zeros(total,1);

    ID = strings(total,1);
    SourceID = strings(total,1);
    Model = strings(total,1);
    Severity = strings(total,1);

    BeforeMSE = zeros(total,1);
    AfterMSE = zeros(total,1);

    BeforePSNR = zeros(total,1);
    AfterPSNR = zeros(total,1);

    BeforeSSIM = zeros(total,1);
    AfterSSIM = zeros(total,1);

    DeltaPSNR = zeros(total,1);
    DeltaSSIM = zeros(total,1);

    PeakPairs = zeros(total,1);
    Time_ms = zeros(total,1);

    Improved = false(total,1);
    Unchanged = false(total,1);
    Degraded = false(total,1);

    TP = NaN(total,1);
    FP = NaN(total,1);
    FN = NaN(total,1);

    % Clean-image outputs

    cleanTotal = nValues*sourceCount;

    CleanParameterValue = zeros(cleanTotal,1);

    CleanSourceID = strings(cleanTotal,1);

    CleanMSE = zeros(cleanTotal,1);
    CleanSSIM = zeros(cleanTotal,1);
    CleanMaxError = zeros(cleanTotal,1);
    CleanPeakPairs = zeros(cleanTotal,1);

    % ========================================
    % 4. Parameter sweep
    % ========================================

    index = 0;
    cleanIndex = 0;

    for k = 1:nValues

        params = baseParams;

        params.(paramName) = values(k);

        fprintf('\n============================\n');

        fprintf('%s = %.4f | %d/%d\n', ...
            paramName,values(k),k,nValues);

        fprintf('============================\n');

        for i = 1:count

            index = index+1;

            I = cleanImages{i};
            G = corruptedImages{i};

            [R,details] = ...
                run_filter(G,params,options.method,corruptedSpectra{i},i);

            e = evaluate_restoration( ...
                I,G,R,1e-3);

            ParameterValue(index) = values(k);

            ID(index) = ids(i);
            SourceID(index) = sources(i);
            Model(index) = models(i);
            Severity(index) = severities(i);

            BeforeMSE(index) = e.BeforeMSE;
            AfterMSE(index) = e.AfterMSE;

            BeforePSNR(index) = e.BeforePSNR;
            AfterPSNR(index) = e.AfterPSNR;

            BeforeSSIM(index) = e.BeforeSSIM;
            AfterSSIM(index) = e.AfterSSIM;

            DeltaPSNR(index) = e.DeltaPSNR;
            DeltaSSIM(index) = e.DeltaSSIM;

            PeakPairs(index) = ...
                sum(details.PeakCount);

            Time_ms(index) = ...
                details.ExecutionTime*1000;

            Improved(index) = e.Improved;
            Unchanged(index) = e.Unchanged;
            Degraded(index) = e.Degraded;

            % ================================
            % Frequency detection evaluation
            % ================================

            if eligible(i)

                p = groundTruth{i};

                M = size(G,1);
                N = size(G,2);

                Mp = size(details.OriginalSpectrum,1);
                Np = size(details.OriginalSpectrum,2);

                C = size(G,3);

                tp = 0;
                fp = 0;
                fn = 0;

                for c = 1:C

                    peaks = details.Peaks{c};

                    if isempty(peaks)

                        detected = zeros(0,2);

                    else

                        detected = [ ...
                            [peaks.FrequencyX].', ...
                            [peaks.FrequencyY].'];

                    end

                    if models(i)=="color"

                        truth = [
                            p.u(c)/N,p.v(c)/M
                        ];

                    else

                        truth = [ ...
                            p.u(:)/N,p.v(:)/M];

                    end

                    detection = ...
                        evaluate_peak_detection( ...
                            detected,truth,Mp,Np,2);

                    tp = tp+detection.TruePositive;
                    fp = fp+detection.FalsePositive;
                    fn = fn+detection.FalseNegative;

                end

                TP(index) = tp;
                FP(index) = fp;
                FN(index) = fn;

            end

            if mod(i,8)==0 || i==count

                fprintf('[%d/%d] Completed\n', ...
                    i,count);

            end

        end

        % ====================================
        % 5. Clean-image protection tests
        % ====================================

        for j = 1:sourceCount

            cleanIndex = cleanIndex+1;

            I = cleanImages{firstIndices(j)};

            [R,details] = ...
                run_filter(I,params,options.method,cleanSpectra{j},count+j);

            CleanParameterValue(cleanIndex) = ...
                values(k);

            CleanSourceID(cleanIndex) = ...
                uniqueSources(j);

            CleanMSE(cleanIndex) = ...
                custom_mse(I,R);

            CleanSSIM(cleanIndex) = ...
                custom_ssim(I,R);

            CleanMaxError(cleanIndex) = ...
                max(abs(I(:)-R(:)));

            CleanPeakPairs(cleanIndex) = ...
                sum(details.PeakCount);

        end

    end

    % ========================================
    % 6. Build detailed result tables
    % ========================================

    results = table( ...
        ParameterValue,ID,SourceID,Model,Severity, ...
        BeforeMSE,AfterMSE, ...
        BeforePSNR,AfterPSNR, ...
        BeforeSSIM,AfterSSIM, ...
        DeltaPSNR,DeltaSSIM, ...
        PeakPairs,Time_ms, ...
        Improved,Unchanged,Degraded, ...
        TP,FP,FN);

    cleanResults = table( ...
        CleanParameterValue,CleanSourceID, ...
        CleanMSE,CleanSSIM, ...
        CleanMaxError,CleanPeakPairs, ...
        'VariableNames', ...
        {'ParameterValue','SourceID', ...
         'MSE','SSIM','MaxError','PeakPairs'});

    % ========================================
    % 7. Aggregate parameter performance
    % ========================================

    ParameterValue = values;

    Precision = zeros(nValues,1);
    Recall = zeros(nValues,1);
    F1 = zeros(nValues,1);

    MeanDeltaPSNR = zeros(nValues,1);
    MeanDeltaSSIM = zeros(nValues,1);

    ImprovementRate = zeros(nValues,1);
    UnchangedRate = zeros(nValues,1);
    DegradationRate = zeros(nValues,1);

    MeanCleanMSE = zeros(nValues,1);
    MeanCleanSSIM = zeros(nValues,1);

    CleanFalseDetectionRate = zeros(nValues,1);
    CleanPreservationRate = zeros(nValues,1);

    MeanPeakPairs = zeros(nValues,1);
    MeanTime_ms = zeros(nValues,1);

    for k = 1:nValues

        selected = ...
            results.ParameterValue==values(k);

        A = results(selected,:);

        B = cleanResults( ...
            cleanResults.ParameterValue==values(k),:);

        tp = sum(A.TP,'omitnan');
        fp = sum(A.FP,'omitnan');
        fn = sum(A.FN,'omitnan');

        Precision(k) = safe_divide(tp,tp+fp);
        Recall(k) = safe_divide(tp,tp+fn);

        F1(k) = safe_divide( ...
            2*tp,2*tp+fp+fn);

        MeanDeltaPSNR(k) = mean(A.DeltaPSNR);

        MeanDeltaSSIM(k) = mean(A.DeltaSSIM);

        ImprovementRate(k) = ...
            100*mean(A.Improved);

        UnchangedRate(k) = ...
            100*mean(A.Unchanged);

        DegradationRate(k) = ...
            100*mean(A.Degraded);

        MeanCleanMSE(k) = mean(B.MSE);

        MeanCleanSSIM(k) = mean(B.SSIM);

        CleanFalseDetectionRate(k) = ...
            100*mean(B.PeakPairs>0);

        CleanPreservationRate(k) = ...
            100*mean(B.MaxError<=1e-10);

        MeanPeakPairs(k) = mean(A.PeakPairs);

        MeanTime_ms(k) = mean(A.Time_ms);

    end

    summary = table( ...
        ParameterValue,Precision,Recall,F1, ...
        MeanDeltaPSNR,MeanDeltaSSIM, ...
        ImprovementRate,UnchangedRate, ...
        DegradationRate,MeanCleanMSE, ...
        MeanCleanSSIM,CleanFalseDetectionRate, ...
        CleanPreservationRate, ...
        MeanPeakPairs,MeanTime_ms);

    % ========================================
    % 8. Export results
    % ========================================

    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    if ~options.export, return; end
    outputDir = create_experiment_directory(fullfile( ...
        projectRoot,'outputs','optimization'),[paramName '_' char(baseParams.family)]);

    writetable(results,fullfile( ...
        outputDir,'detailed_results.csv'));

    writetable(cleanResults,fullfile( ...
        outputDir,'clean_results.csv'));

    writetable(summary,fullfile( ...
        outputDir,'summary.csv'));

    save(fullfile(outputDir,'configuration.mat'), ...
        'baseParams','paramName','values','datasetDir');

    fprintf('\nOptimization completed.\n');

    fprintf('Restoration experiments: %d\n',total);

    fprintf('Clean experiments: %d\n',cleanTotal);

    fprintf('Output: %s\n',outputDir);

    disp(summary);

end


function result = safe_divide(a,b)

    if b == 0
        result = NaN;
    else
        result = a/b;
    end

end

function [R,details] = run_filter(I,params,method,F,sweepIndex)
if strcmp(method,'iterative')
    [R,details] = adaptive_moire_filter(I,params);
else
    [R,details] = adaptive_moire_filter_optimized(I,params,F,sweepIndex);
end
end
