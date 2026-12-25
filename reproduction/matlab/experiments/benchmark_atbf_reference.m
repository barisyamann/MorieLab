function S = benchmark_atbf_reference(folder)
% Compare the independently implemented ATBF adaptation on the frozen tuning set.
f = load(fullfile(folder,'configuration.mat'),'dataset','config','selection','profile');
c = f.config;
n = c; n.useConservativeLocal = false; n.useSpectralReconstruction = false;
g = n; g.parameters.family = 'gaussian';
m = c; m.useConservativeLocal = false; m.parameters.reconstructionStrength = 1;
s = m; s.parameters.reconstructionStrength = 0.8;
methods = struct('Name',{"gaussian_notch","butterworth_notch","median_replacement","soft_replacement","ATBF_paper_adaptation"}, ...
    'Config',{g,n,m,s,n},'Category',{"blind","blind","blind","blind","literature"});
[~,S] = benchmark_all_algorithms(fullfile(f.dataset,'validation'),"validation",methods, ...
    fullfile(folder,'literature'),f.profile,[],f.selection.TuningIDs);
writetable(S,fullfile(folder,'literature_reference_comparison.csv'));
end
