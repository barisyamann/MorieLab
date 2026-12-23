function run_msf_crmd_tip2018(inDir, outRoot, modes, limit)
% RUN_MSF_CRMD_TIP2018 Apply frozen MSF_CRMD (fitted on FHDMi, no refit) to the
% TIP2018 test inputs (256x256 PNGs, ESDNet protocol) and write PNG outputs.
%
%   inDir   folder with <name>.png moire inputs (written by python/tip_classical.py export)
%   outRoot results root; one sub-folder per mode
%   modes   cellstr of 'moire_only' | 'full_dc' | 'full_tone' (default: all three)
%   limit   >0: only the first LIMIT images (timing / smoke tests)
%
% Resumable: images whose output PNG already exists are skipped.
% Metrics are computed in Python (tip_classical.py score) with the same code as the CNN.

if nargin < 3 || isempty(modes)
    modes = {'moire_only', 'full_dc', 'full_tone'};
end
if nargin < 4
    limit = 0;
end
projectRoot = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
addpath(genpath(fullfile(projectRoot, 'src', 'classical')));

files = dir(fullfile(inDir, '*.png'));
names = sort({files.name});
if limit > 0
    names = names(1:min(limit, numel(names)));
end
model = msf_crmd_load_model();

for m = 1:numel(modes)
    mode = modes{m};
    switch mode
        case 'moire_only'
            opts = msf_crmd_options('enable_photometric', false);
        case 'full_dc'
            opts = msf_crmd_options('enable_photometric', true, 'photometric_model', 'dc');
        case 'full_tone'
            opts = msf_crmd_options('enable_photometric', true, 'photometric_model', 'tone');
        otherwise
            error('MoireLab:TIP:UnknownMode', 'Unknown mode %s', mode);
    end
    outDir = fullfile(outRoot, mode);
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end
    todo = names(~cellfun(@(n) exist(fullfile(outDir, n), 'file') == 2, names));
    fprintf('%s: %d images, %d to do\n', mode, numel(names), numel(todo));
    t0 = tic;
    for k = 1:numel(todo)
        I = imread(fullfile(inDir, todo{k}));
        R = msf_crmd_restore(I, model, opts);
        tmp = fullfile(outDir, ['tmp_' todo{k}]);
        imwrite(im2uint8(min(max(R, 0), 1)), tmp);
        movefile(tmp, fullfile(outDir, todo{k}));
        if mod(k, 500) == 0 || k == numel(todo)
            fprintf('  %s %d/%d  %.3f s/img\n', mode, k, numel(todo), toc(t0) / k);
        end
    end
end
end
