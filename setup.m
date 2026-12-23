function setup()
% SETUP  Klasik yöntemin (src/classical) klasörlerini MATLAB yoluna ekler.
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root, 'src', 'classical')));
addpath(fullfile(root, 'tests', 'matlab'));
fprintf('MoireLab: src/classical yola eklendi.\n');
end
