function tm = msf_crmd_load_tone_model(path)
% MSF_CRMD_LOAD_TONE_MODEL Load the frozen tone-curve stage (checkpoints/classical/tone_curve_model.json).
if nargin < 1 || isempty(path)
    root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    path = fullfile(root, 'checkpoints', 'classical', 'tone_curve_model.json');
end
tm = jsondecode(fileread(path));
% jsondecode turns the 3 x [28 x F] weight list into a 3x28xF array.
if ~iscell(tm.W)
    W = tm.W;
    tm.W = {squeeze(W(1, :, :)), squeeze(W(2, :, :)), squeeze(W(3, :, :))};
end
tm.knots = tm.knots(:)';
tm.levels = tm.levels(:)';
end
