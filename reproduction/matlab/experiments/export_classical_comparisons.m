function export_classical_comparisons(folder)
% Named comparison tables derived from the same measured validation and test rows.
comparisons = {
    'color_space_comparison',["v3","v3_ycbcr"];
    'joint_rgb_benchmark',["v3","v3_joint_mean","v3_joint_maximum", ...
        "v3_joint_consensus","v3_joint_confidence"];
    'global_local_comparison',["v3","v4","v5","v5_global-local","v5_local-global"];
    'fusion_benchmark',["v3","v4","v5","v5_global-local","v5_local-global","v5_automatic"];
    'strategy_selection_benchmark',["v5","v5_automatic"]};
performance = fullfile(folder,'performance');
detection = fullfile(folder,'detection');
if ~isfolder(performance), mkdir(performance); end
if ~isfolder(detection), mkdir(detection); end
runtime = table();
memory = table();
for split = ["validation","test"]
    phase = fullfile(folder,split,'measurements.mat');
    if ~isfile(phase), continue; end
    data = load(phase,'T','S');
    T = data.T;
    S = data.S;
    for j = 1:size(comparisons,1)
        selected = ismember(S.Algorithm,comparisons{j,2});
        writetable(S(selected,:),fullfile(folder,split,comparisons{j,1}+".csv"));
    end
    run = S(:,{'Algorithm','Category','N','MedianRuntime_ms','StdRuntime_ms', ...
        'MinRuntime_ms','MaxRuntime_ms','MeanFourier_ms','MeanDetection_ms', ...
        'MeanMask_ms','MeanReconstruction_ms'});
    run.Split = repmat(split,height(run),1);
    memoryRows = S(:,{'Algorithm','Category','N','MeanWorkingDetailBytes'});
    memoryRows.Split = repmat(split,height(S),1);
    runtime = [runtime; run];
    memory = [memory; memoryRows];
    selected = ~isnan(T.TP);
    if any(selected)
        fields = {'ID','SourceID','Algorithm','Model','Severity','TP','FP','FN', ...
            'MeanLocalizationBins','MaxLocalizationBins','PeakCount'};
        writetable(T(selected,fields),fullfile(detection,split+"_detailed.csv"));
        summary = summarize_paired(T(selected,:),{'Algorithm','Model'});
        writetable(summary,fullfile(detection,split+"_summary.csv"));
    end
end
if ~isempty(runtime), writetable(runtime,fullfile(performance,'runtime.csv')); end
if ~isempty(memory), writetable(memory,fullfile(performance,'memory.csv')); end
end
