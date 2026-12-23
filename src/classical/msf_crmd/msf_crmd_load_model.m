function model = msf_crmd_load_model(modelPath)
% MSF_CRMD_LOAD_MODEL Load frozen MSF_CRMD v2 parameters fitted strictly on
% the FHDMi train subset (249 images, zero validation access).

if nargin < 1 || isempty(modelPath)
    thisDir = fileparts(mfilename('fullpath'));
    projectRoot = fileparts(fileparts(fileparts(thisDir)));
    modelPath = fullfile(projectRoot, 'checkpoints', 'classical', 'msf_crmd_model.json');
end

if ~isfile(modelPath)
    error('MoireLab:MSF_CRMD:ModelNotFound', ...
        'Frozen MSF_CRMD model JSON not found: %s', modelPath);
end

raw = jsondecode(fileread(modelPath));

model = struct();
model.algorithm = char(raw.algorithm);
model.fitted_on = char(raw.fitted_on);
model.tile_size = double(raw.tile_size);
model.stride = double(raw.stride);
model.bin_edges = double(raw.bin_edges(:));
model.wiener_start_bin = double(raw.wiener_start_bin);
model.use_chroma_bin1 = logical(raw.use_chroma_bin1);
model.W_wiener = double(raw.W_wiener);             % [14 x 3 x 3]
model.edge_sigma = double(raw.edge_sigma);
model.chroma_boost_thr = double(raw.chroma_boost_thr);
model.chroma_boost_scale = double(raw.chroma_boost_scale);
model.chroma_guide_radius = double(raw.chroma_guide_radius);
model.chroma_guide_eps = double(raw.chroma_guide_eps);
model.chroma_guide_blend = double(raw.chroma_guide_blend);
model.global_lambda = double(raw.global_lambda);
model.global_mean = double(raw.global_mean(:)');   % [1 x 39]
model.global_std = double(raw.global_std(:)');     % [1 x 39]
model.W_global = double(raw.W_global);             % [79 x 3]
model.local_lambda = double(raw.local_lambda);
model.W_local = double(raw.W_local);               % [55 x 3]
model.model_path = char(modelPath);
end
