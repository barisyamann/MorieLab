function folder = prepare_classical_experiment(profile,optimizationFile,resumeFolder,guardFile)
% Validate the source split and write the full experiment definition before evaluation.
if nargin < 2, optimizationFile = ''; end
if nargin < 3, resumeFolder = ''; end
if nargin < 4, guardFile = ''; end
profile = validatestring(profile,{'quick','standard','full'});
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataset = fullfile(root,'data','synthetic_v2');
manifest = readtable(fullfile(dataset,'source_manifest.csv'), ...
    'Format','%s%s%s%s','Delimiter',',','ReadVariableNames',true,'TextType','string');
assert(height(manifest)==numel(unique(manifest.SourceID)),'Source IDs overlap.');
M = readtable(fullfile(dataset,'metadata.csv'),TextType='string');
assert(height(unique(M(:,{'SourceID','Split'})))==height(manifest),'Dataset split leakage.');
assert(numel(unique(M.ID))==height(M),'Duplicate image IDs.');
[found,where] = ismember(M.SourceID,manifest.SourceID);
assert(all(found) && all(M.Split==manifest.Split(where)),'Manifest split mismatch.');
datasetSignature = dataset_signature(dataset);
if strlength(resumeFolder)>0 && isfile(fullfile(resumeFolder,'configuration.mat'))
    folder = resumeFolder;
    frozen = load(fullfile(folder,'configuration.mat'));
    assert(strcmp(profile,frozen.profile) && isequal(datasetSignature,frozen.datasetSignature), ...
        'Profile or frozen dataset changed.');
    return
else
    if strcmp(profile,'full')
        assert(isfile(optimizationFile),'Full comparison requires a completed optimization MAT file.');
    end
    chosen = [];
    if strlength(optimizationFile)>0
        selected = load(optimizationFile,'best','config');
        assert(endsWith(string(selected.config.datasetDir),"/validation"), ...
            'Optimization artifact must come from validation.');
        if strcmp(profile,'full')
            assert(strcmp(selected.config.profile,'full') && strcmp(selected.config.datasetID,'synthetic_v2'), ...
                'Full comparison requires full validation optimization on synthetic_v2.');
        end
        chosen = selected.best.Balanced;
    end
    [methods,ablations,localGrid] = classical_experiment_methods(chosen);
    if strlength(guardFile)>0
        guards = load(guardFile,'selected','profile');
        assert(strcmp(guards.profile,'full'),'A full validation comparison is required for guarded settings.');
        methods = [methods guards.selected];
        if strlength(resumeFolder)>0
            candidate = best_validated_global(fullfile(resumeFolder,'ablation','measurements.mat'));
            methods = [methods candidate];
        end
    end
    if strlength(resumeFolder)>0
        folder = resumeFolder;
        assert(isfolder(folder),'Component run directory does not exist.');
    else
        folder = create_experiment_directory(fullfile(root,'outputs','final'),profile);
    end
    seed = 42;
    save(fullfile(folder,'configuration.mat'),'profile','dataset','datasetSignature','seed', ...
        'optimizationFile','guardFile','methods','ablations','localGrid');
end
end

function signature = dataset_signature(dataset)
files = dir(fullfile(dataset,'**','*'));
files = files(~[files.isdir]);
signature = string({files.folder})' + "/" + string({files.name})' ...
    + ":" + string([files.bytes]') + ":" + string([files.datenum]');
end


function candidate = best_validated_global(file)
candidate = struct('Name',{},'Config',{},'Category',{});
if ~isfile(file), return; end
records = load(file,'S','methods','profile','cleanSummary');
assert(strcmp(records.profile,'full'),'Advanced selection requires full validation ablations.');
[found,index] = ismember(records.S.Algorithm,records.cleanSummary.Algorithm);
assert(all(found),'Ablation lacks clean source results.');
clean = records.cleanSummary.mean_SSIM(index);
names = [records.methods.Name];
variant = string(arrayfun(@(m)m.Config.algorithm,records.methods,'UniformOutput',false));
keep = records.S.Precision>=0.90 & clean>=0.99 & records.S.DegradationRate<=5;
keep = keep & ismember(records.S.Algorithm,names(variant=="v3"));
if ~any(keep), return; end
rows = records.S(keep,:);
[~,best] = max(rows.MeanDeltaPSNR);
candidate = records.methods(names==rows.Algorithm(best));
candidate.Name = "v3_ablation_"+candidate.Name;
end
