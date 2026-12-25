function folder = create_experiment_directory(parent,label)
% CREATE_EXPERIMENT_DIRECTORY Allocate a unique run directory.
if ~isfolder(parent)
    mkdir(parent);
end
[~,token] = fileparts(tempname(parent));
stamp = char(datetime('now','TimeZone','Europe/Istanbul', ...
    'Format','yyyyMMdd_HHmmss'));
folder = fullfile(parent,[char(label) '_' stamp '_' token]);
[ok,message] = mkdir(folder);
assert(ok && isempty(message),'Cannot allocate experiment directory: %s',message);
end
