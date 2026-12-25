function setup()
% SETUP  Adds the folders of the classical method (src/classical) to the MATLAB path.
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root, 'src', 'classical')));
addpath(fullfile(root, 'tests', 'matlab'));
fprintf('MoireLab: src/classical added to the path.\n');
end
