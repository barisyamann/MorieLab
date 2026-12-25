function folder = benchmark_classical_v6(dataset,profile,folder,stage,worker)
% Prepare/freeze, execute and aggregate the classical V6 experiment.
setup;
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<1, dataset=fullfile(root,'data','synthetic_v3'); end
if nargin<2, profile='quick'; end
profile = validatestring(profile,{'quick','full'});
if nargin<3 || isempty(folder)
    folder = create_experiment_directory(fullfile(root,'outputs','classical_v6'),profile);
end
if nargin<4, stage='all'; end
if nargin<5, worker=[]; end
file = fullfile(folder,'configuration.mat');
if any(strcmp(stage,{'all','prepare'})) && ~isfile(file)
    prepare(dataset,profile,folder);
end
if strcmp(stage,'prepare'), return; end
frozen = load(file);
assert(strcmp(frozen.profile,profile) && strcmp(frozen.dataset,dataset),'Frozen benchmark does not match requested data.');
if any(strcmp(stage,{'validation','test'}))
    split = string(stage);
    methods = frozen.validationMethods;
    if split=="test"
        assert(strcmp(profile,'full'),'Held-out evaluation requires full profile.');
        assert(split_finished(dataset,folder,'validation'),'Complete validation before starting held-out evaluation.');
        methods = frozen.finalMethods;
    end
    benchmark_all_algorithms(fullfile(dataset,split),split,methods,fullfile(folder,split),profile,worker);
    return
end
if strcmp(stage,'all')
    benchmark_classical_v6(dataset,profile,folder,'validation');
    if strcmp(profile,'full'), benchmark_classical_v6(dataset,profile,folder,'test'); end
end
assert(any(strcmp(stage,{'all','report'})),'Unknown V6 benchmark stage.');
[T,V] = benchmark_all_algorithms(fullfile(dataset,'validation'),"validation", ...
    frozen.validationMethods,fullfile(folder,'validation'),profile);
writetable(T,fullfile(folder,'validation_results.csv'));
run_classical_v6_ablation(fullfile(dataset,'validation'),folder,frozen.config,profile,V);
S = V(ismember(V.Algorithm,[frozen.finalMethods.Name]),:);
test = table();
if strcmp(profile,'full')
    [test,S] = benchmark_all_algorithms(fullfile(dataset,'test'),"test", ...
        frozen.finalMethods,fullfile(folder,'test'),profile);
    writetable(test,fullfile(folder,'final_test_results.csv'));
end
writetable(S,fullfile(folder,'algorithm_summary.csv'));
source = fullfile(folder,'validation');
if strcmp(profile,'full'), source = fullfile(folder,'test'); end
for f = ["model_summary.csv","severity_summary.csv","sources.csv"]
    copyfile(fullfile(source,f),fullfile(folder,f));
end
copyfile(fullfile(source,'clean_summary.csv'),fullfile(folder,'clean_preservation.csv'));
write_report(folder,frozen,V,S);
export_v6_figures(folder,frozen,S,test);
end

function prepare(dataset,profile,folder)
if strcmp(profile,'full')
    counts = validate_dataset_v3(dataset);
    assert(all(counts.Pairs>0),'The independent V3 dataset is incomplete.');
    writetable(counts,fullfile(folder,'dataset_summary.csv'));
elseif isfile(fullfile(dataset,'dataset_integrity.csv'))
    copyfile(fullfile(dataset,'dataset_integrity.csv'),fullfile(folder,'dataset_summary.csv'));
end
validation = fullfile(dataset,'validation');
M = readtable(fullfile(validation,'metadata.csv'),TextType='string',Delimiter=',');
assert(all(M.Split=="validation"),'Parameter selection is validation-only.');
ids = compose("%06d",str2double(string(M.ID)));
sources = unique(M.SourceID,'stable');
tuning = ismember(M.SourceID,sources(1:min(2,end)));
tuningIDs = ids(tuning);
benchmark_local_fft_diagnostics(folder);
cfg = restoration_default_config('v6');
cfg.useSpectralReconstruction = false;
methods = method("fast_v1",restoration_default_config('v1_fft'));
pure = cfg; pure.parameters.statisticalWeight = 0;
methods(end+1) = method("power_law",pure);
for weight = [0.25 0.5 0.75]
    for alpha = [5 6 7]
        c = cfg; c.parameters.statisticalWeight = weight; c.parameters.alpha = alpha;
        methods(end+1) = method("fusion_"+weight+"_"+alpha,c);
    end
end
[~,D] = benchmark_all_algorithms(validation,"validation",methods,fullfile(folder,'statistical'),profile,[],tuningIDs);
clean = load(fullfile(folder,'statistical','measurements.mat'),'cleanSummary');
D = add_clean(D,clean.cleanSummary);
writetable(D,fullfile(folder,'detection_comparison.csv'));
writetable(D,fullfile(folder,'statistical','parameter_summary.csv'));
copyfile(fullfile(folder,'statistical','clean_results.csv'),fullfile(folder,'statistical','clean_detection_results.csv'));
[selected,qualified] = choose(D,D.Algorithm~="fast_v1",true);
if qualified
    cfg = methods([methods.Name]==selected).Config;
end

c = cfg; c.parameters.family = 'gaussian';
reconstruct = [method("gaussian_notch",c),method("butterworth_notch",cfg)];
c = cfg; c.useSpectralReconstruction = true; c.parameters.reconstructionStrength = 1;
reconstruct(end+1) = method("median_replacement",c);
c.parameters.reconstructionStrength = 0.8;
reconstruct(end+1) = method("soft_replacement",c);
[~,Q] = benchmark_all_algorithms(validation,"validation",reconstruct,fullfile(folder,'reconstruction'),profile,[],tuningIDs);
clean = load(fullfile(folder,'reconstruction','measurements.mat'),'cleanSummary');
Q = add_clean(Q,clean.cleanSummary);
writetable(Q,fullfile(folder,'reconstruction_comparison.csv'));
copyfile(fullfile(folder,'reconstruction','clean_summary.csv'),fullfile(folder,'reconstruction','clean_preservation.csv'));
[selectedReconstruction,reconstructionQualified] = choose(Q,endsWith(Q.Algorithm,"replacement"),true);
cfg.useSpectralReconstruction = true;
if reconstructionQualified
    cfg.parameters.reconstructionStrength = reconstruct([reconstruct.Name]==selectedReconstruction).Config.parameters.reconstructionStrength;
end

% Two local rounds with fixed choices. Focus on the models that need local support.
localIDs = ids(tuning & ismember(M.Model,["single","localized","spatial","curved"]));
c = cfg;
c.parameters.maxPeaks = 0; c.useStatisticalDetection = false;
c.useSpectralReconstruction = false; c.useConservativeLocal = true;
c.conservativeLocal.UseGlobalGuidance = false;
c.conservativeLocal.UseNeighbors = false;
c.conservativeLocal.UseConfidence = false;
locals = [method("original_v4",restoration_default_config('v4')),method("local_parameters",c)];
c.conservativeLocal.UseConfidence = true;
locals(end+1) = method("local_conservative_64",c);
c.conservativeLocal.UseNeighbors = true;
locals(end+1) = method("local_neighbors_64",c);
c.conservativeLocal.BlockSize = 128;
c.conservativeLocal.Alpha = 8;
c.conservativeLocal.BackgroundWindow = 7;
locals(end+1) = method("local_neighbors_128",c);
[LT,L] = benchmark_all_algorithms(validation,"validation",locals,fullfile(folder,'local'),profile,[],localIDs);
clean = load(fullfile(folder,'local','measurements.mat'),'cleanSummary');
L = add_clean(L,clean.cleanSummary);
writetable(L,fullfile(folder,'local_comparison.csv'));
writetable(LT(LT.Model=="spatial",:),fullfile(folder,'local','spatial_model_results.csv'));
copyfile(fullfile(folder,'local','clean_summary.csv'),fullfile(folder,'local','clean_preservation.csv'));
[name,localQualified] = choose(L,startsWith(L.Algorithm,"local_neighbors"),false);
if localQualified
    spatial = LT(LT.Model=="spatial" & LT.Algorithm==name,:);
    localQualified = height(spatial)>0 && mean(spatial.DeltaPSNR)>0;
end
if localQualified
    cfg.conservativeLocal = locals([locals.Name]==name).Config.conservativeLocal;
    cfg.conservativeLocal.UseGlobalGuidance = true;
end

[~,ablation] = run_classical_v6_ablation(validation,folder,cfg,profile,table());
finalMethods = [method("identity",restoration_default_config('corrupted')),ablation(1), ...
    method("v2",restoration_default_config('v2')),method("v3",restoration_default_config('v3')), ...
    method("v4",restoration_default_config('v4')),method("v5",restoration_default_config('v5')),ablation([2 4])];
if localQualified, finalMethods(end+1)=ablation(5); end
validationMethods = [finalMethods,ablation(3)];
if ~localQualified, validationMethods(end+1)=ablation(5); end
config = cfg;
selection = struct('StatisticalQualified',qualified,'ReconstructionQualified',reconstructionQualified, ...
    'LocalQualified',localQualified,'TuningIDs',tuningIDs,'LocalIDs',localIDs);
save(fullfile(folder,'configuration.mat'),'dataset','profile','config','validationMethods','finalMethods','selection');
fid = fopen(fullfile(folder,'configuration.json'),'w');
fprintf(fid,'%s\n',jsonencode(struct('Dataset',dataset,'Profile',profile,'Config',config, ...
    'FinalMethods',finalMethods,'Selection',selection),PrettyPrint=true));
fclose(fid);
end

function e = method(name,config)
e = struct('Name',string(name),'Config',config,'Category',"blind");
end

function T = add_clean(T,C)
[found,idx] = ismember(T.Algorithm,C.Algorithm);
assert(all(found),'Clean preservation records are incomplete.');
T.CleanSSIM = C.mean_SSIM(idx);
T.CleanMSE = C.mean_MSE(idx);
T.FalseDetectionRate = C.FalseDetectionRate(idx);
end

function [name,yes] = choose(S,keep,requirePrecision)
keep = keep & S.CleanSSIM>=0.99 & S.DegradationRate<=5 & S.MeanDeltaPSNR>0;
if requirePrecision, keep = keep & S.Precision>=0.9; end
candidates = sortrows(S(keep,:),'MeanDeltaPSNR','descend');
yes = ~isempty(candidates);
name = "";
if yes, name=candidates.Algorithm(1); end
end

function yes = split_finished(dataset,folder,split)
M = readtable(fullfile(dataset,split,'metadata.csv'),TextType='string',Delimiter=',');
id = compose("%06d",str2double(string(M.ID)));
yes = all(isfile(fullfile(folder,split,'checkpoints',id+".mat")));
end

function write_report(folder,f,V,S)
fid = fopen(fullfile(folder,'final_classical_report.md'),'w');
fprintf(fid,'# MoireLab V6 classical restoration\n\n');
fprintf(fid,'Experiment profile **%s**. Configurations were frozen after the validation measurement.\n\n',f.profile);
fprintf(fid,'Statistical selection threshold %d, spectral correction selection threshold %d, local inclusion threshold %d.\n\n', ...
    f.selection.StatisticalQualified,f.selection.ReconstructionQualified,f.selection.LocalQualified);
if ~f.selection.LocalQualified
    fprintf(fid,'The local branch was measured experimentally in the validation ablation. The main final V6 configuration uses global spectral restoration.\n\n');
end
report_table(fid,'Validation',V);
if strcmp(f.profile,'full'), report_table(fid,'Independent final test',S); end
fprintf(fid,'\nFrequency matching was done for the single, multi, color and off-bin models with a two-FFT-bin tolerance.\n');
fclose(fid);
end

function report_table(fid,label,S)
fprintf(fid,'## %s\n\n',label);
fprintf(fid,'| Method | N | Mean ΔPSNR (dB) | Median ΔPSNR | ΔSSIM | Degradation (%%) | Precision | Recall | F1 | Median time (ms) |\n');
fprintf(fid,'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for k = 1:height(S)
    fprintf(fid,'| %s | %d | %.3f | %.3f | %.4f | %.2f | %.4f | %.4f | %.4f | %.2f |\n',S.Algorithm(k),S.N(k), ...
        S.MeanDeltaPSNR(k),S.MedianDeltaPSNR(k),S.MeanDeltaSSIM(k),S.DegradationRate(k), ...
        S.Precision(k),S.Recall(k),S.F1(k),S.MedianRuntime_ms(k));
end
fprintf(fid,'\n');
end
