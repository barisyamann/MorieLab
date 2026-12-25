function [T,S] = benchmark_all_algorithms(dataset,split,methods,folder,profile,worker,subset)
% Streaming paired experiment, with a recoverable checkpoint for each image.
% Optional [workerIndex workerCount] writes disjoint checkpoints without aggregation.
workerOnly = nargin >= 6 && ~isempty(worker);
if ~workerOnly, worker = [1 1]; end
validateattributes(worker,{'numeric'},{'vector','numel',2,'integer','positive'});
assert(worker(1)<=worker(2),'Worker index is outside the partition.');
T = table();
S = table();
profile = validatestring(profile,{'quick','standard','full'});
assert(isfolder(dataset) && isfile(fullfile(dataset,'metadata.csv')),'Dataset unavailable: %s',dataset);
M = readtable(fullfile(dataset,'metadata.csv'),TextType='string');
assert(height(M)>0 && all(M.Split==split),'Metadata does not match requested split.');
M.ID = compose("%06d",str2double(string(M.ID)));
if nargin>=7 && ~isempty(subset), M=M(ismember(M.ID,subset),:); end
assert(~isempty(M),'Benchmark selection has no images.');
switch profile
    case 'quick'
        [~,selected] = unique(M.Model,'stable');
        M = M(selected,:);
    case 'standard'
        [~,selected] = unique(M(:,{'Model','Severity'}),'stable');
        M = M(selected,:);
end
if ~isfolder(folder), mkdir(folder); end
checkpoints = fullfile(folder,'checkpoints');
if ~isfolder(checkpoints), mkdir(checkpoints); end
exampleDir = fullfile(folder,'restored');
if ~isfolder(exampleDir), mkdir(exampleDir); end
codes = strings(numel(methods),1);
for k = 1:numel(methods), codes(k) = methods(k).Name; end
assert(numel(unique(codes))==numel(codes),'Algorithm labels must be unique.');
rows = cell(height(M),1);
cleanRows = table();
fprintf('%s %s: %d images, %d methods\n',split,profile,height(M),numel(methods));
for i = worker(1):worker(2):height(M)
    id = M.ID(i);
    checkpoint = fullfile(checkpoints,id+".mat");
    sourceFiles = [fullfile(dataset,"clean",id+".png"), ...
        fullfile(dataset,"corrupted",id+".png"),fullfile(dataset,"patterns",id+".mat")];
    signature = input_signature(sourceFiles);
    if isfile(checkpoint)
        snapshot = load(checkpoint,'imageResults','methods','profile','sourceRow','signature');
        assert(isequal(snapshot.methods,methods) && isequal(snapshot.profile,profile) && ...
            isequaln(snapshot.sourceRow,M(i,:)),'Image checkpoint configuration changed.');
        if isfield(snapshot,'signature')
            assert(isequal(snapshot.signature,signature),'Image checkpoint source data changed.');
        end
        rows{i} = snapshot.imageResults;
        continue
    end
    I = load_image(sourceFiles(1));
    G = load_image(sourceFiles(2));
    baseline = evaluate_restoration(I,G,G);
    pointEligible = any(M.Model(i)==["single","multi","color","offbin"]);
    record = load(sourceFiles(3),'p');
    truth = record.p;
    imageRows = struct([]);
    example = i==find(M.Model==M.Model(i),1);
    if example
        imwrite(I,fullfile(exampleDir,id+'_clean.png'));
        imwrite(G,fullfile(exampleDir,id+'_corrupted.png'));
    end
    for k = 1:numel(methods)
        method = methods(k);
        if method.Category=="oracle"
            if ~pointEligible, continue; end
            [R,detail] = restore_oracle(G,truth,M.Model(i),method.Config.parameters.family);
        else
            [R,detail] = run_benchmark_method(G,method);
        end
        e = evaluate_restoration(I,G,R,method.Config.metricTolerance,baseline);
        e.ID = id; e.SourceID = M.SourceID(i); e.Model = M.Model(i);
        e.Split = M.Split(i); e.Severity = M.Severity(i);
        e.Algorithm = method.Name; e.Category = method.Category;
        e.Runtime_ms = 1000*detail.Runtime;
        e.Fourier_ms = 1000*detail.FourierTime;
        e.Detection_ms = 1000*detail.DetectionTime;
        e.Mask_ms = 1000*detail.MaskGenerationTime;
        e.Reconstruction_ms = 1000*detail.ReconstructionTime;
        e.PeakCount = NaN;
        if ~isempty(detail.PeakCount), e.PeakCount = sum(detail.PeakCount); end
        e.ImaginaryResidual = detail.ImaginaryResidual;
        e.ClippingRatio = detail.ClippingRatio;
        e.EdgeRMSE = edge_error(I,R);
        noise = G-I;
        if norm(noise(:))>0
            residual = R-I;
            e.MoireProjectionRemaining = sum(residual(:).*noise(:))/sum(noise(:).^2);
        else
            e.MoireProjectionRemaining = NaN;
        end
        e.WorkingDetailBytes = NaN;
        d = whos('detail');
        e.WorkingDetailBytes = d.bytes;
        e.TP = NaN; e.FP = NaN; e.FN = NaN;
        e.MeanLocalizationBins = NaN; e.MaxLocalizationBins = NaN;
        if pointEligible && ~isempty(detail.DetectedPeaks) && ...
                ~strcmp(method.Config.colorMode,'ycbcr') && ~startsWith(method.Name,'v5') && ...
                ~strcmp(method.Config.algorithm,'v5')
            [counts,errors] = evaluate_channels(detail,truth,M.Model(i),size(G));
            e.TP = counts(1); e.FP = counts(2); e.FN = counts(3);
            if ~isempty(errors)
                e.MeanLocalizationBins = mean(errors);
                e.MaxLocalizationBins = max(errors);
            end
        end
        if isempty(imageRows), imageRows = e; else, imageRows(end+1) = e; end
        if example && method.Category=="blind" && method.Name~="corrupted"
            imwrite(R,fullfile(exampleDir,id+'_'+method.Name+'.png'));
            if ~isempty(detail.ConfidenceMap)
                imwrite(detail.ConfidenceMap,fullfile(exampleDir,id+'_'+method.Name+'_confidence.png'));
            end
            if isfield(detail,'FusionWeightMap')
                imwrite(detail.FusionWeightMap,fullfile(exampleDir,id+'_'+method.Name+'_fusion_weight.png'));
            end
        end
    end
    imageResults = struct2table(imageRows);
    rows{i} = imageResults;
    sourceRow = M(i,:);
    tmp = [tempname(checkpoints) '.mat'];
    save(tmp,'imageResults','methods','profile','sourceRow','signature');
    [ok,msg] = movefile(tmp,checkpoint);
    assert(ok,'%s',msg);
    fprintf('[%d/%d] %s %s %s\n',i,height(M),split,id,M.Model(i));
end
if workerOnly, return; end
T = vertcat(rows{:});
T.DatasetID = repmat(string(dataset_id(dataset)),height(T),1);
T.Seed = repmat(42,height(T),1);
T.AlgorithmVersion = repmat("classical-1",height(T),1);
aggregate = fullfile(folder,'measurements.mat');
required = ["summary.csv","detailed_results.csv","model_summary.csv","severity_summary.csv", ...
    "clean_results.csv","clean_summary.csv","restoration_comparison.png"];
if isfile(aggregate) && all(isfile(fullfile(folder,required)))
    previous = load(aggregate,'T','S','methods','profile','dataset','split');
    if isequaln(T,previous.T) && isequal(methods,previous.methods) && ...
            strcmp(profile,previous.profile) && strcmp(dataset,previous.dataset) && ...
            strcmp(split,previous.split)
        S = previous.S;
        return
    end
end
S = summarize_paired(T,{'Category','Algorithm'});
V = T(T.Category=="blind",:);
oracleIDs = unique(T.ID(T.Category=="oracle"));
writetable(T,fullfile(folder,'detailed_results.csv'));
writetable(S,fullfile(folder,'summary.csv'));
writetable(summarize_paired(V,{'Algorithm','Model'}),fullfile(folder,'model_summary.csv'));
writetable(summarize_paired(V,{'Algorithm','Severity'}),fullfile(folder,'severity_summary.csv'));
writetable(summarize_paired(V,{'Algorithm','SourceID'}),fullfile(folder,'sources.csv'));
if ~isempty(oracleIDs)
    matched = T(ismember(T.ID,oracleIDs),:);
    writetable(summarize_paired(matched,{'Category','Algorithm'}),fullfile(folder,'point_model_comparison.csv'));
end
[~,first] = unique(M.SourceID,'stable');
for i = first'
    I = load_image(fullfile(dataset,'clean',M.ID(i)+'.png'));
    for k = find([methods.Category]~="oracle")
        [R,detail] = run_benchmark_method(I,methods(k));
        peaks = sum(detail.PeakCount,'all');
        rgbError = NaN;
        if size(I,3)==3
            A = custom_rgb2ycbcr(I); B = custom_rgb2ycbcr(R);
            residual = A(:,:,2:3)-B(:,:,2:3);
            rgbError = sqrt(mean(residual(:).^2));
        end
        record = table(M.SourceID(i),methods(k).Name,custom_mse(I,R),custom_ssim(I,R), ...
            max(abs(I(:)-R(:))),peaks,edge_error(I,R),rgbError, ...
            'VariableNames',{'SourceID','Algorithm','MSE','SSIM','MaxError','PeakCount','EdgeRMSE','ChromaRMSE'});
        cleanRows = [cleanRows; record];
    end
end
cleanSummary = groupsummary(cleanRows,'Algorithm','mean',{'MSE','SSIM','MaxError','EdgeRMSE','ChromaRMSE'});
cleanSummary.FalseDetectionRate = zeros(height(cleanSummary),1);
cleanSummary.StrictPreservationRate = zeros(height(cleanSummary),1);
for k = 1:height(cleanSummary)
    subset = cleanRows(cleanRows.Algorithm==cleanSummary.Algorithm(k),:);
    cleanSummary.FalseDetectionRate(k) = 100*mean(subset.PeakCount>0);
    cleanSummary.StrictPreservationRate(k) = 100*mean(subset.MaxError<=1e-10);
end
writetable(cleanRows,fullfile(folder,'clean_results.csv'));
writetable(cleanSummary,fullfile(folder,'clean_summary.csv'));
D = T(~isnan(T.TP),:);
if ~isempty(D)
    writetable(D,fullfile(folder,'detection_results.csv'));
    writetable(summarize_paired(D,{'Algorithm','Model'}),fullfile(folder,'detection_summary.csv'));
    writetable(D(D.Model=="offbin",:),fullfile(folder,'subpixel_benchmark.csv'));
    writetable(D(D.FP>0 | D.FN>0,:),fullfile(folder,'detection_errors.csv'));
end
save(fullfile(folder,'measurements.mat'),'T','S','cleanRows','cleanSummary','methods','profile','dataset','split');
fig = figure('Visible','off','Position',[100 100 1350 680]);
tiledlayout(fig,1,3);
fields = ["DeltaPSNR","DeltaSSIM","Runtime_ms"];
for k = 1:numel(fields)
    nexttile;
    boxchart(categorical(V.Algorithm),V.(fields(k)));
    ylabel(fields(k),'Interpreter','none'); xtickangle(65);
end
exportgraphics(fig,fullfile(folder,'restoration_comparison.png')); close(fig);
end

function signature = input_signature(paths)
signature = zeros(numel(paths),2);
for i = 1:numel(paths)
    info = dir(paths(i));
    assert(isscalar(info),'Missing benchmark input: %s',paths(i));
    signature(i,:) = [info.bytes info.datenum];
end
end

function id = dataset_id(folder)
[parent,~] = fileparts(folder);
[~,id] = fileparts(parent);
end

function errorValue = edge_error(I,R)
dy = diff(I,1,1)-diff(R,1,1);
dx = diff(I,1,2)-diff(R,1,2);
errorValue = sqrt((sum(dx(:).^2)+sum(dy(:).^2))/max(1,numel(dx)+numel(dy)));
end

function [counts,errors] = evaluate_channels(d,p,model,dimensions)
M = dimensions(1); N = dimensions(2);
Mp = size(d.OriginalSpectrum,1); Np = size(d.OriginalSpectrum,2);
counts = [0 0 0];
errors = [];
for c = 1:numel(d.DetectedPeaks)
    peaks = d.DetectedPeaks{c};
    centers = [[peaks.FrequencyX]',[peaks.FrequencyY]'];
    actual = expected_frequencies(p,model,c,M,N);
    result = evaluate_peak_detection(centers,actual,Mp,Np,2);
    counts = counts+[result.TruePositive,result.FalsePositive,result.FalseNegative];
    errors = [errors; result.MatchedDistances];
end
end

function f = expected_frequencies(p,model,c,M,N)
if model=="color"
    f = [p.u(c)/N,p.v(c)/M];
else
    f = [p.u(:)/N,p.v(:)/M];
end
end

function [R,d] = restore_oracle(I,truth,model,family)
t = tic;
F = custom_fftshift2(custom_image_fft(I,'vectorized'));
[M,N,C] = size(F);
H = ones(M,N,C);
p = struct('order',2,'preserveDC',true,'radius',2/min(M,N));
for c = 1:C
    p.centers = expected_frequencies(truth,model,c,size(I,1),size(I,2));
    H(:,:,c) = create_frequency_filter(M,N,'notchreject',family,p);
end
[R,d] = apply_filter_to_spectrum(F,H,size(I),'vectorized');
d.Runtime = toc(t);
d.FourierTime = NaN; d.DetectionTime = NaN; d.MaskGenerationTime = NaN;
d.PeakCount = []; d.DetectedPeaks = [];
end

function [R,d] = run_benchmark_method(I,method)
if method.Category=="literature"
    [R,d] = restore_atbf_reference(I);
else
    [R,d] = restore_moire_image(I,method.Config);
end
end
