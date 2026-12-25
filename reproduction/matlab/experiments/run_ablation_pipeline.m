function folder = run_ablation_pipeline(folder,profile,ablations)
setup();
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin < 1 || strlength(folder)==0
    folder = create_experiment_directory(fullfile(root,'outputs','final'),'ablation');
end
if nargin < 2, profile = 'full'; end
if nargin < 3, [~,ablations] = classical_experiment_methods(); end
[T,S] = benchmark_all_algorithms(fullfile(root,'data','synthetic_v2','validation'), ...
    "validation",ablations,folder,profile);
writetable(T,fullfile(folder,'ablation_results.csv'));
writetable(S,fullfile(folder,'ablation_summary.csv'));
detection = T(~isnan(T.TP),:);
writetable(detection,fullfile(folder,'detection_ablation.csv'));
masks = ismember(T.Algorithm,["reference_v3","circular_mask","directional_mask","region_soft_mask","point_support"]);
writetable(T(masks,:),fullfile(folder,'mask_comparison.csv'));
writetable(summarize_paired(T(masks,:),{'Algorithm','Model'}), ...
    fullfile(folder,'directional_filter_benchmark.csv'));
end
