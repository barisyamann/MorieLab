function export_v6_figures(folder,frozen,S,T)
% Generate aggregate figures and representative paired examples.
figdir = fullfile(folder,'figures');
examples = fullfile(folder,'restored');
if ~isfolder(figdir), mkdir(figdir); end
if ~isfolder(examples), mkdir(examples); end
split = "test";
if isempty(T)
    data = load(fullfile(folder,'validation','measurements.mat'),'T');
    T = data.T;
    split = "validation";
end
labels = categorical(S.Algorithm);
chart = figure(Visible='off',Position=[100 100 1200 750]);
tiledlayout(chart,2,2);
nexttile; bar(labels,S.MeanDeltaPSNR); ylabel('Mean delta PSNR (dB)'); xtickangle(35);
nexttile; bar(labels,S.MeanDeltaSSIM); ylabel('Mean delta SSIM'); xtickangle(35);
nexttile; bar(labels,S.MedianRuntime_ms); ylabel('Median runtime (ms)'); xtickangle(35);
nexttile; bar(labels,[S.Precision,S.Recall,S.F1]); ylabel('Detection score'); xtickangle(35);
legend('Precision','Recall','F1',Location='best');
exportgraphics(chart,fullfile(figdir,'algorithm_comparison.png')); close(chart);

clean = readtable(fullfile(folder,split,'clean_summary.csv'),TextType='string');
ablation = readtable(fullfile(folder,'ablation_summary.csv'),TextType='string');
models = readtable(fullfile(folder,'model_summary.csv'),TextType='string');
chart = figure(Visible='off',Position=[100 100 1200 800]);
tiledlayout(chart,2,2);
nexttile; bar(categorical(clean.Algorithm),clean.mean_SSIM); ylabel('Mean clean SSIM'); xtickangle(35);
nexttile; bar(categorical(clean.Algorithm),clean.FalseDetectionRate); ylabel('False detection rate (%)'); xtickangle(35);
nexttile; bar(categorical(ablation.Algorithm),ablation.MeanDeltaPSNR); ylabel('Ablation mean delta PSNR (dB)'); xtickangle(35);
nexttile;
chosen = models.Algorithm=="fast_v1" | models.Algorithm=="v6_statistical_reconstruction";
[G,model,algorithm] = findgroups(models.Model(chosen),models.Algorithm(chosen));
values=splitapply(@mean,models.MeanDeltaPSNR(chosen),G);
categories = unique(model,'stable');
classes = unique(algorithm,'stable');
Y = NaN(numel(categories),numel(classes));
for k=1:numel(values), Y(categories==model(k),classes==algorithm(k))=values(k); end
bar(categorical(categories),Y); ylabel('Mean delta PSNR by model (dB)'); xtickangle(35);
legend(classes,Interpreter='none',Location='best');
exportgraphics(chart,fullfile(figdir,'protection_models_ablation.png')); close(chart);

rows = T(T.Algorithm=="v6_statistical_reconstruction",:);
rows = sortrows(rows,'DeltaPSNR');
selected = [1,round(height(rows)/2),height(rows)];
tags = ["lowest","median","highest"];
for k=1:numel(tags)
    id = rows.ID(selected(k));
    label = tags(k)+"_"+id;
    cleanImage = load_image(fullfile(frozen.dataset,split,'clean',id+".png"));
    input = load_image(fullfile(frozen.dataset,split,'corrupted',id+".png"));
    baseline = restore_moire_image(input,restoration_default_config('v1_fft'));
    [output,d] = restore_moire_image(input,frozen.config);
    chart = figure(Visible='off',Position=[100 100 1350 640]);
    tiledlayout(chart,2,4);
    show_image(cleanImage,'Clean reference');
    show_image(input,'Corrupted');
    show_image(baseline,'Fast V1');
    show_image(output,'V6');
    show_image(mean(abs(output-cleanImage),3),'Absolute reference error');
    show_image(log1p(abs(d.OriginalSpectrum(:,:,1))),'Original spectrum');
    show_image(log1p(abs(d.FilteredSpectrum(:,:,1))),'Restored spectrum');
    if isfield(d,'NaturalSpectrum'), show_image(log1p(d.NaturalSpectrum{1}),'Estimated natural power'); end
    exportgraphics(chart,fullfile(examples,label+".png")); close(chart);
end
if ~isempty(rows)
    id = rows.ID(selected(2));
    input = load_image(fullfile(frozen.dataset,split,'corrupted',id+".png"));
    [~,d] = restore_moire_image(input,frozen.config);
    if isfield(d,'StatisticalResidual')
        chart = figure(Visible='off',Position=[100 100 1100 700]);
        tiledlayout(chart,2,2);
        show_image(d.StatisticalResidual{1},'Statistical residual');
        p = frozen.config.parameters; p.useMultiScale=false; p.useRadialBackground=false;
        A = analyze_moire_spectrum(d.OriginalSpectrum(:,:,1),p);
        show_image(A.Residual,'Local residual');
        show_image(d.CombinedDetectionScore{1},'Combined score');
        show_image(log1p(abs(d.OriginalSpectrum(:,:,1))),'Detected peaks');
        ax = gca; hold(ax,'on'); peaks=d.DetectedPeaks{1};
        if ~isempty(peaks), scatter(ax,[peaks.Column],[peaks.Row],30,'r','filled'); end
        exportgraphics(chart,fullfile(figdir,'frequency_detection.png')); close(chart);
    end
end
localData = load(fullfile(folder,'local','measurements.mat'),'T');
m = localData.T(localData.T.Model=="spatial",:);
if ~isempty(m)
    id = m.ID(1);
    I = load_image(fullfile(frozen.dataset,'validation','corrupted',id+".png"));
    [~,d] = conservative_local_filter(I,frozen.config.conservativeLocal);
    chart = figure(Visible='off');
    tiledlayout(chart,1,2);
    show_image(I,'Validation spatial input');
    show_image(d.ConfidenceMap,'Experimental local confidence');
    exportgraphics(chart,fullfile(figdir,'local_confidence.png')); close(chart);
end
end

function show_image(I,label)
ax = nexttile;
if size(I,3)==3
    image(ax,I);
else
    imagesc(ax,I); colorbar(ax);
end
axis(ax,'image','off'); title(ax,label);
end
