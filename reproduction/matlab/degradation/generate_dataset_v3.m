function [metadata,manifest] = generate_dataset_v3(inputDir,outputDir,seed)
% Reuse the V2 degradations with an independent, source-level split.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin < 1, inputDir = fullfile(root,'data','raw_v3'); end
if nargin < 2, outputDir = fullfile(root,'data','synthetic_v3'); end
if nargin < 3, seed = 2026; end
validateattributes(seed,{'numeric'},{'scalar','integer','nonnegative','finite'});
[ok,info] = fileattrib(inputDir);
assert(ok && info.directory,'Dataset V3 source directory is missing.');
inputDir = info.Name;
manifest = split_source_images(inputDir,[0.60 0.20 0.20],seed);
assignments = fullfile(inputDir,'source_splits.csv');
if isfile(assignments)
    source = readtable(assignments,TextType='string',Delimiter=',');
    [found,idx] = ismember(manifest.Source_Image,source.Source_Image);
    assert(all(found) && height(source)==height(manifest) && ...
        numel(unique(source.Source_Image))==height(source),'Source assignment mismatch.');
    manifest.Split = source.Split(idx);
    if ismember('SceneID',source.Properties.VariableNames)
        manifest.SceneID = source.SceneID(idx);
    end
    if ismember('Provenance',source.Properties.VariableNames)
        manifest.Provenance = source.Provenance(idx);
    end
end
if ~ismember('SceneID',manifest.Properties.VariableNames)
    manifest.SceneID = manifest.SourceID;
end
validate_dataset_v3(manifest);
old = fullfile(root,'data','synthetic_v2','test','metadata.csv');
if isfile(old)
    oldSources = readtable(old,TextType='string',Delimiter=',');
    assert(~any(ismember(lower(manifest.Source_Image(manifest.Split=="test")), ...
        lower(oldSources.Source_Image))),'V2 test source appears in V3 final test.');
    % Compare decoded pixels as well as filenames to catch renamed V2 images.
    for name = unique(oldSources.Source_Image)'
        previous = load_image(fullfile(root,'data','raw_v2',name));
        for k = find(manifest.Split=="test")'
            assert(~isequal(previous,load_image(manifest.Source_Path(k))), ...
                'Renamed V2 test source appears in V3 final test.');
        end
    end
end
[metadata,manifest] = generate_dataset_v2(inputDir,outputDir,1,manifest,seed);
validation = validate_dataset_v3(outputDir);
writetable(validation,fullfile(outputDir,'dataset_integrity.csv'));
save(fullfile(outputDir,'generation.mat'),'seed');
end
