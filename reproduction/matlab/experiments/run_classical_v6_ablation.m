function [S,methods] = run_classical_v6_ablation(dataset,folder,config,profile,measured)
% Predefined single-component comparisons on a common validation split.
if nargin<1, dataset=fullfile('data','synthetic_v3','validation'); end
if nargin<2, folder=create_experiment_directory('outputs/classical_v6','ablation'); end
if nargin<3, config=restoration_default_config('v6'); end
if nargin<4, profile='quick'; end
a = restoration_default_config('v1_fft');
b = config;
b.useSpectralReconstruction = false; b.useConservativeLocal = false; b.useStatisticalDetection = true;
c = b;
c.useStatisticalDetection = false; c.useSpectralReconstruction = true;
d = config;
d.useStatisticalDetection = true; d.useSpectralReconstruction = true; d.useConservativeLocal = false;
e = d;
e.useConservativeLocal = true;
methods = struct('Name',{"fast_v1","v6_statistical","v6_reconstruction_only","v6_statistical_reconstruction","v6_statistical_reconstruction_local"}, ...
    'Config',{a,b,c,d,e},'Category',{"blind","blind","blind","blind","blind"});
if nargin>=5 && isempty(measured)
    S = table();
    return
elseif nargin>=5
    S = measured(ismember(measured.Algorithm,[methods.Name]),:);
else
    [~,S] = benchmark_all_algorithms(dataset,"validation",methods,fullfile(folder,'ablation'),profile);
end
assert(height(S)==numel(methods),'Ablation measurements are incomplete.');
writetable(S,fullfile(folder,'ablation_summary.csv'));
end
