function [selected,folder] = run_advanced_guard_search(profile,folder,worker)
% Compare conservative advanced configurations on validation only.
setup();
if nargin < 1, profile = 'quick'; end
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin < 2
    folder = create_experiment_directory(fullfile(root,'outputs','optimization'),'advanced_guards');
end
methods = struct('Name',{},'Config',{},'Category',{});
for algorithm = ["v2","v3","v4","v5"]
    for alpha = [9 12]
        c = restoration_default_config(algorithm);
        c.parameters.alpha = alpha;
        c.parameters.scaleFusion = 'mean';
        c.parameters.minResidual = 1.25;
        c.parameters.maxPeaks = 2;
        c.parameters.family = 'gaussian';
        c.parameters.maxWidthBins = 2;
        c.parameters.maxStrength = 0.45;
        if algorithm=="v4" || algorithm=="v5"
            c.parameters.minFrequency = 0.035;
            c.parameters.widthFraction = 0.60;
        end
        methods(end+1) = struct('Name',algorithm+"_guard_"+alpha,'Config',c,'Category',"blind");
    end
end
if nargin >= 3
    benchmark_all_algorithms(fullfile(root,'data','synthetic_v2','validation'), ...
        "validation",methods,folder,profile,worker);
    selected = methods([]);
    return
end
[~,S] = benchmark_all_algorithms(fullfile(root,'data','synthetic_v2','validation'), ...
    "validation",methods,folder,profile);
clean = readtable(fullfile(folder,'clean_summary.csv'),TextType='string');
[found,index] = ismember(S.Algorithm,clean.Algorithm);
assert(all(found),'Missing clean image protection results.');
S.CleanSSIM = clean.mean_SSIM(index);
isGlobal = startsWith(S.Algorithm,"v2") | startsWith(S.Algorithm,"v3");
S.Eligible = S.CleanSSIM>=0.99 & S.DegradationRate<=5 & S.MeanDeltaPSNR>0 ...
    & (~isGlobal | S.Precision>=0.9);
selected = methods([]);
for algorithm = ["v2","v3","v4","v5"]
    indices = find(S.Eligible & startsWith(S.Algorithm,algorithm));
    if isempty(indices), continue; end
    [~,best] = max(S.MeanDeltaPSNR(indices));
    label = S.Algorithm(indices(best));
    selected(end+1) = methods([methods.Name]==label);
end
writetable(S,fullfile(folder,'guard_selection.csv'));
save(fullfile(folder,'guard_selection.mat'),'selected','S','profile');
fprintf('Selected %d of %d conservative configurations.\n',numel(selected),numel(methods));
end
