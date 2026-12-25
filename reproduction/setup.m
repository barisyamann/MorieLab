function setup()

    projectRoot = fileparts(mfilename("fullpath"));
    
    matlabRoot = fullfile(projectRoot,"matlab");

    addpath(genpath(matlabRoot));

    % Display project information
    fprintf('\n');
    fprintf('====================================\n');
    fprintf('         MOIRELAB PROJECT\n');
    fprintf('====================================\n');

    fprintf('Project Root:\n%s\n', projectRoot);

    fprintf('\nMATLAB paths configured.\n');
    fprintf('Environment is ready.\n\n');
end 
