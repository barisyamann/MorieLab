function [best,folder] = run_adaptive_optimization(config)
% Validation-only coordinate search with one atomic checkpoint per candidate.
setup();
if nargin < 1, config = optimization_default_config(); end
config.profile = validatestring(config.profile,{'quick','standard','full'});
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
metadata = readtable(fullfile(config.datasetDir,'metadata.csv'),TextType='string');
assert(height(metadata)>0 && all(metadata.Split=="validation"),'A validation split is required.');
ids = str2double(string(metadata.ID));
if strcmp(config.profile,'quick')
    [~,first] = unique(metadata.Model,'stable');
    ids = ids(first);
elseif strcmp(config.profile,'standard')
    [~,first] = unique(metadata(:,{'Model','Severity'}),'stable');
    ids = ids(first);
end
options = struct('ids',ids,'method','vectorized','export',false);
checkpointConfig = rmfield(config,'checkpoint');
datasetFiles = dir(fullfile(config.datasetDir,'**','*'));
datasetFiles = datasetFiles(~[datasetFiles.isdir]);
signature = string({datasetFiles.folder})' + "/" + string({datasetFiles.name})' ...
    + ":" + string([datasetFiles.bytes]') + ":" + string([datasetFiles.datenum]');
if strlength(config.checkpoint)==0
    folder = create_experiment_directory(fullfile(root,'outputs','optimization'),config.profile);
    save(fullfile(folder,'configuration.mat'),'checkpointConfig','signature','ids');
else
    folder = config.checkpoint;
    previous = load(fullfile(folder,'configuration.mat'));
    assert(isequal(previous.checkpointConfig,checkpointConfig) && ...
        isequal(previous.signature,signature) && isequal(previous.ids,ids), ...
        'Checkpoint configuration or dataset has changed.');
end

stages = table();
allDetails = table();
allClean = table();
cache = containers.Map('KeyType','char','ValueType','any');
for file = dir(fullfile(folder,'candidate_*.mat'))'
    record = load(fullfile(folder,file.name),'entry');
    cache(jsonencode(record.entry.params)) = record.entry;
end
base = adaptive_default_params();
base.family = 'gaussian';
alpha = 4.5:0.25:6.5;
alphaArchive = [];
if config.reuseAlpha && isequal(sort(ids),sort(str2double(string(metadata.ID)))) && ...
        strcmp(config.datasetID,'synthetic_v2')
    alphaArchive = load_archived_alpha(root,config.datasetDir,base,ids);
end
if ~isempty(alphaArchive)
    alpha = unique([alpha,alphaArchive.summary.ParameterValue']);
end
base = search(base,'fine_alpha','alpha',alpha);
base = search(base,'background_window','backgroundWindow',[3 5 7 9 11 15]);
passes = 1+strcmp(config.profile,'full');
for pass = 1:passes
    for k = 1:size(config.peakGrid,1)
        base = search(base,'peak_parameters',config.peakGrid{k,:});
    end
end
for family = ["gaussian","butterworth"]
    params = base;
    params.family = char(family);
    grid = config.notchGrid;
    if family=="butterworth", grid(end+1,:) = {'order',1:4}; end
    for pass = 1:passes
        for k = 1:size(grid,1)
            params = search(params,'notch_parameters',grid{k,:});
        end
    end
end
[~,uniqueIndices] = unique(stages.Configuration,'stable');
uniqueResults = stages(uniqueIndices,:);
[chosen,front,eligible] = select_best_parameters(uniqueResults,config.constraints);
best = struct();
names = fieldnames(chosen);
for k = 1:numel(names)
    index = chosen.(names{k});
    best.(names{k}) = [];
    if ~isempty(index), best.(names{k}) = jsondecode(uniqueResults.Configuration(index)); end
end
writetable(stages,fullfile(folder,'optimization_history.csv'));
uniqueResults.Eligible = eligible;
writetable(uniqueResults,fullfile(folder,'optimization_summary.csv'));
writetable(uniqueResults(front,:),fullfile(folder,'pareto_front.csv'));
writetable(allDetails,fullfile(folder,'detailed_results.csv'));
writetable(allClean,fullfile(folder,'clean_results.csv'));
save(fullfile(folder,'best_parameters.mat'),'best','uniqueResults','chosen','config');
fid = fopen(fullfile(folder,'best_parameters.json'),'w');
fprintf(fid,'%s\n',jsonencode(best,PrettyPrint=true));
fclose(fid);
write_plots();
plot_optimization_breakdowns(folder);
fid = fopen(fullfile(folder,'optimization_report.md'),'w');
fprintf(fid,'# Validation optimization\n\nProfile %s. %d images. Seed %d.\n\n',config.profile,numel(ids),config.seed);
fprintf(fid,'%d of %d distinct candidates met all thresholds.\n',nnz(eligible),height(uniqueResults));
fprintf(fid,'Balanced selects by PSNR, F1, then runtime among eligible candidates. Other winners are unconstrained.\n');
fprintf(fid,'Archived runtimes describe their original execution. Coordinate search uses measured quality and thresholds.\n');
fclose(fid);

    function next = search(params,stage,name,values)
        values = unique([params.(name) values],'stable');
        block = table();
        for value = values
            candidate = params;
            candidate.(name) = value;
            if candidate.minWidthBins>candidate.maxWidthBins, continue; end
            key = jsonencode(candidate);
            if isKey(cache,key)
                entry = cache(key);
            else
                fprintf('%s / %s / %s = %g\n',stage,candidate.family,name,value);
                reused = [];
                if strcmp(stage,'fine_alpha') && ~isempty(alphaArchive)
                    reused = find(alphaArchive.summary.ParameterValue==value,1);
                end
                if isempty(reused)
                    [S,D,C] = sweep_adaptive_parameter(config.datasetDir,name,value,params,options);
                    source = "vectorized_cached_forward";
                else
                    S = alphaArchive.summary(reused,:);
                    D = alphaArchive.details(alphaArchive.details.ParameterValue==value,:);
                    C = alphaArchive.clean(alphaArchive.clean.ParameterValue==value,:);
                    source = S.Archive;
                    S.Archive = [];
                end
                D.ID = string(compose("%06d",str2double(string(D.ID))));
                entry = struct('params',candidate,'summary',S,'details',D,'clean',C,'source',source);
                tmp = [tempname(folder) '.mat'];
                save(tmp,'entry');
                [ok,msg] = movefile(tmp,fullfile(folder,sprintf('candidate_%04d.mat',cache.Count+1)));
                assert(ok,'%s',msg);
                cache(key) = entry;
            end
            row = entry.summary;
            row.ParameterValue = value;
            row.Stage = string(stage);
            row.Parameter = string(name);
            row.Family = string(candidate.family);
            row.Configuration = string(key);
            row.DatasetID = string(config.datasetID);
            row.AlgorithmVersion = string(config.algorithmVersion);
            if entry.source~="vectorized_cached_forward"
                row.AlgorithmVersion = "adaptive-v1";
            end
            row.Seed = config.seed;
            row.Source = entry.source;
            if ~ismember(string(key),stages_configuration()) && ...
                    (isempty(block) || ~ismember(string(key),block.Configuration))
                D = entry.details;
                C = entry.clean;
                D.Configuration = repmat(string(key),height(D),1);
                C.Configuration = repmat(string(key),height(C),1);
                allDetails = [allDetails; D];
                allClean = [allClean; C];
            end
            block = [block; row];
        end
        stages = [stages; block];
        [ranked,front] = select_best_parameters(block,config.constraints);
        idx = ranked.Balanced;
        if isempty(idx)
            merit = block.MeanDeltaPSNR;
            merit(~front) = -Inf;
            [~,idx] = max(merit);
        end
        next = jsondecode(block.Configuration(idx));
    end

    function keys = stages_configuration()
        keys = strings(0,1);
        if ~isempty(stages), keys = stages.Configuration; end
    end

    function write_plots()
        for stage = unique(stages.Stage)'
            stageFolder = fullfile(folder,stage);
            if ~isfolder(stageFolder), mkdir(stageFolder); end
            rows = stages(stages.Stage==stage,:);
            writetable(rows,fullfile(stageFolder,'summary.csv'));
            for family = unique(rows.Family)'
                for param = unique(rows.Parameter)'
                    sub = rows(rows.Family==family & rows.Parameter==param,:);
                    if isempty(sub), continue; end
                    fig = plot_parameter_sweep(sub,param+"_"+family,stageFolder);
                    close(fig);
                end
            end
        end
        fig = figure('Visible','off');
        tiledlayout(fig,1,3);
        nexttile; scatter(uniqueResults.Recall,uniqueResults.Precision); xlabel('Recall'); ylabel('Precision');
        nexttile; scatter(uniqueResults.MeanTime_ms,uniqueResults.MeanDeltaPSNR); xlabel('Runtime (ms)'); ylabel('Delta PSNR (dB)');
        nexttile; scatter(uniqueResults.F1,uniqueResults.MeanDeltaPSNR); hold on
        scatter(uniqueResults.F1(front),uniqueResults.MeanDeltaPSNR(front),'filled'); xlabel('F1'); ylabel('Delta PSNR (dB)');
        exportgraphics(fig,fullfile(folder,'tradeoffs.png')); close(fig);
        writetable(groupsummary(allDetails,{'Configuration','Model'},'mean','DeltaPSNR'),fullfile(folder,'models.csv'));
        writetable(groupsummary(allDetails,{'Configuration','Severity'},'mean','DeltaPSNR'),fullfile(folder,'severity.csv'));
    end
end

function archived = load_archived_alpha(root,datasetDir,params,ids)
archived = struct('summary',table(),'details',table(),'clean',table());
if ~strcmp(char(datasetDir),fullfile(root,'data','synthetic_v2','validation'))
    archived = [];
    return
end
for run = dir(fullfile(root,'outputs','optimization','alpha_gaussian_*'))'
    path = fullfile(run.folder,run.name);
    if ~isfile(fullfile(path,'configuration.mat')), continue; end
    cfg = load(fullfile(path,'configuration.mat'));
    if ~strcmp(cfg.paramName,'alpha') || ~isequal(cfg.baseParams,params) || ...
            ~endsWith(string(cfg.datasetDir),"data/synthetic_v2/validation")
        continue
    end
    S = readtable(fullfile(path,'summary.csv'));
    D = readtable(fullfile(path,'detailed_results.csv'),TextType='string');
    C = readtable(fullfile(path,'clean_results.csv'),TextType='string');
    for name = ["Improved","Unchanged","Degraded"]
        D.(name) = ismember(lower(string(D.(name))),["1","true"]);
    end
    for value = setdiff(S.ParameterValue,table_values(archived.summary))'
        rows = D.ParameterValue==value;
        cleanRows = C.ParameterValue==value;
        selected = S(S.ParameterValue==value,:);
        if ~isequal(sort(str2double(string(D.ID(rows)))),sort(ids)), continue; end
        selected.Archive = string(run.name);
        archived.summary = [archived.summary; selected];
        archived.details = [archived.details; D(rows,:)];
        archived.clean = [archived.clean; C(cleanRows,:)];
    end
end
if isempty(archived.summary), archived = []; end
end

function values = table_values(T)
values = [];
if ~isempty(T), values = T.ParameterValue; end
end
