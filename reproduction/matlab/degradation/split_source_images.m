
function manifest = ...
    split_source_images(inputDir,ratios,seed)

    % SPLIT_SOURCE_IMAGES
    % Splits clean source images before degradation.

    if nargin < 2
        ratios = [0.70 0.15 0.15];
    end

    if nargin < 3
        seed = 42;
    end

    if ~isfolder(inputDir)
        error('Source directory not found.');
    end

    validateattributes(ratios,{'numeric'}, ...
        {'vector','numel',3,'finite','positive'});

    if abs(sum(ratios)-1)>1e-10
        error('Ratios must sum to one.');
    end

    % ==============================
    % 1. Discover image files
    % ==============================

    entries = dir(inputDir);

    extensions = [ ...
        ".png",".jpg",".jpeg", ...
        ".tif",".tiff",".bmp"];

    names = strings(0,1);
    paths = strings(0,1);

    for i = 1:numel(entries)

        if entries(i).isdir
            continue;
        end

        [~,~,extension] = ...
            fileparts(entries(i).name);

        if ~ismember( ...
                lower(string(extension)),extensions)

            continue;
        end

        names(end+1,1) = ...
            string(entries(i).name);

        paths(end+1,1) = string(fullfile( ...
            entries(i).folder,entries(i).name));

    end

    % Deterministic initial ordering
    [names,order] = sort(names);
    paths = paths(order);

    count = numel(names);

    if count<3
        error('At least 3 source images required.');
    end

    % ==============================
    % 2. Reproducible random split
    % ==============================

    previousRng = rng;
    cleanup = onCleanup(@()rng(previousRng));

    rng(seed,'twister');

    permutation = randperm(count);

    nTrain = max(1,floor(count*ratios(1)));

    nValidation = max(1,floor(count*ratios(2)));

    nTrain = min(nTrain,count-2);

    nValidation = min( ...
        nValidation,count-nTrain-1);

    nTest = count-nTrain-nValidation;

    Split = strings(count,1);

    Split(permutation(1:nTrain)) = ...
        "train";

    Split(permutation( ...
        nTrain+1:nTrain+nValidation)) = ...
        "validation";

    Split(permutation( ...
        nTrain+nValidation+1:end)) = ...
        "test";

    % ==============================
    % 3. Source manifest
    % ==============================

    SourceID = compose("SRC%05d",(1:count).');

    Source_Image = names;
    Source_Path = paths;

    manifest = table( ...
        SourceID,Source_Image,Source_Path,Split);

    fprintf('\nSource split completed.\n');

    fprintf('Total: %d\n',count);
    fprintf('Train: %d\n',nTrain);
    fprintf('Validation: %d\n',nValidation);
    fprintf('Test: %d\n',nTest);

end
