function summary = validate_dataset_v3(dataset)
% Check source assignments, decoded duplicates and persisted synthetic pairs.
splits = ["train";"validation";"test"];
manifestOnly = istable(dataset);
if manifestOnly
    sources = dataset;
else
    sources = readtable(fullfile(dataset,'source_manifest.csv'),TextType='string',Delimiter=',');
end
assert(all(ismember(sources.Split,splits)) && all(ismember(splits,sources.Split)), ...
    'All three source splits must be populated.');
assert(numel(unique(sources.SourceID))==height(sources) && ...
    numel(unique(sources.Source_Image))==height(sources),'Duplicate source identifier.');
assert(numel(unique(sources.SceneID))==height(sources),'A scene was counted more than once.');
sourceCount = arrayfun(@(s)nnz(sources.Split==s),splits);
pairCount = zeros(3,1);
% Compare low-resolution luminance signatures, including horizontal reflections.
% The exact copy check also covers filenames and encodings that differ.
thumb = zeros(16,16,height(sources));
for k = 1:height(sources)
    I = load_image(sources.Source_Path(k));
    assert(all(size(I,[1 2])>=256),'Source must support a 256-pixel crop.');
    gray = mean(I,3);
    sample = gray(round(linspace(1,size(gray,1),16)),round(linspace(1,size(gray,2),16)));
    for j = 1:k-1
        previous = thumb(:,:,j);
        direct = sqrt(mean((sample-previous).^2,'all'));
        reflected = sqrt(mean((sample-fliplr(previous)).^2,'all'));
        assert(min(direct,reflected)>0.015,'Possible duplicate scenes: %s and %s.', ...
            sources.Source_Image(j),sources.Source_Image(k));
    end
    thumb(:,:,k) = sample;
end
if ~manifestOnly
    allRows = readtable(fullfile(dataset,'metadata.csv'),TextType='string',Delimiter=',');
    assert(numel(unique(allRows.ID))==height(allRows),'Duplicate pair ID.');
    models = ["single","multi","spatial","color","multiplicative","offbin","localized","curved"];
    levels = ["mild","moderate","severe"];
    [found,idx] = ismember(allRows.SourceID,sources.SourceID);
    assert(all(found) && all(allRows.Split==sources.Split(idx)) && ...
        all(allRows.Source_Image==sources.Source_Image(idx)),'Pair/source manifest mismatch.');
    assert(all(ismember(allRows.Model,models)) && all(ismember(allRows.Severity,levels)), ...
        'Unexpected model or severity.');
    for s = 1:3
        folder = fullfile(dataset,splits(s));
        expected = allRows(allRows.Split==splits(s),:);
        rows = readtable(fullfile(folder,'metadata.csv'),TextType='string',Delimiter=',');
        assert(isequaln(rows,expected),'Split metadata differs from the main manifest.');
        pairCount(s) = height(rows);
        assert(pairCount(s)==24*sourceCount(s) && ...
            height(unique(rows(:,{'SourceID','Model','Severity'})))==height(rows), ...
            'Incomplete model and severity coverage.');
        for k = 1:height(rows)
            id = compose("%06d",str2double(string(rows.ID(k))));
            I = load_image(fullfile(folder,'clean',id+".png"));
            G = load_image(fullfile(folder,'corrupted',id+".png"));
            ref = load(fullfile(folder,'patterns',id+".mat"),'p','effectiveNoise');
            assert(isequal(size(I),[256 256 3],size(G)) && ...
                rows.Height(k)==256 && rows.Width(k)==256,'Invalid pair dimensions.');
            assert(isequal(ref.effectiveNoise,G-I) && ...
                abs(custom_mse(I,G)-rows.MSE(k))<1e-12 && ...
                string(jsonencode(ref.p))==rows.Parameters_JSON(k), ...
                'Saved pair and pattern metadata disagree for %s.',id);
        end
    end
end
summary = table(splits,sourceCount,pairCount,'VariableNames',{'Split','Sources','Pairs'});
end
