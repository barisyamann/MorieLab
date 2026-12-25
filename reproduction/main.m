function varargout = main(task,varargin)
% MAIN Dispatch an explicitly chosen MoireLab task.
setup();
if nargin<1
    task = input(['MoireLab [restore | tests | optimize | quick | standard | full | ' ...
        'fourier | detection | local | ablation | demo | dataset-v3 | v6 | v6-ablation]: '],'s');
end
switch lower(task)
    case 'restore'
        fn = @restore_moire_image;
    case 'tests'
        fn = @run_all_tests;
    case 'optimize'
        if ~isempty(varargin) && ~isstruct(varargin{1})
            varargin{1} = optimization_default_config(varargin{1});
        end
        fn = @run_adaptive_optimization;
    case {'quick','standard','full'}
        fn = @run_classical_pipeline;
        varargin = [{task},varargin];
    case 'fourier'
        fn = @run_fft_optimization_benchmark;
    case 'detection'
        fn = @run_diagnostic_benchmark;
    case 'local'
        fn = @run_local_fft_benchmark;
    case 'ablation'
        fn = @run_ablation_pipeline;
    case 'dataset-v3'
        fn = @generate_dataset_v3;
    case 'v6'
        fn = @benchmark_classical_v6;
    case 'v6-ablation'
        fn = @run_classical_v6_ablation;
    case 'demo'
        fn = @demo_adaptive_filtering;
        if isempty(varargin)
            root = fileparts(mfilename('fullpath'));
            varargin = {fullfile(root,'data','raw_v2','peppers.png'),'single'};
        end
    otherwise
        error('Unknown MoireLab task: %s',task);
end
[varargout{1:nargout}] = fn(varargin{:});
end
