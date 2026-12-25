function run_classical_experiment_worker(folder,stage,index,count)
% Workers may run independently. Aggregation is handled by run_classical_pipeline.
setup();
frozen = load(fullfile(folder,'configuration.mat'));
stage = validatestring(stage,{'validation','test','ablation','local'});
split = "validation";
switch stage
    case 'ablation'
        methods = frozen.ablations;
    case 'local'
        methods = frozen.localGrid;
    otherwise
        methods = frozen.methods;
        split = string(stage);
end
if split=="test"
    assert(strcmp(frozen.profile,'full'),'The held-out test requires the full profile.');
    validation = fullfile(folder,'validation','checkpoints');
    M = readtable(fullfile(frozen.dataset,'validation','metadata.csv'));
    ids = compose("%06d",str2double(string(M.ID)));
    assert(all(isfile(fullfile(validation,ids+".mat"))), ...
        'Complete validation for the frozen comparison before evaluating the test split.');
end
benchmark_all_algorithms(fullfile(frozen.dataset,split),split,methods, ...
    fullfile(folder,stage),frozen.profile,[index count]);
end
