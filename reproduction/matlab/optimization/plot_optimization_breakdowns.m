function plot_optimization_breakdowns(folder)
% Compare selected configurations by model and severity on the same images.
saved = load(fullfile(folder,'best_parameters.mat'),'chosen','uniqueResults');
D = readtable(fullfile(folder,'detailed_results.csv'),TextType='string');
names = ["Balanced","PSNR","F1","Recall","CleanPreservation","Runtime"];
indices = zeros(0,1);
labels = strings(0,1);
for name = names
    row = saved.chosen.(name);
    if isempty(row) || ismember(row,indices), continue; end
    indices(end+1,1) = row;
    labels(end+1,1) = name;
end
fig = figure('Visible','off','Position',[100 100 1050 720]);
tiledlayout(fig,2,1);
for field = ["Model","Severity"]
    outcomes = unique(D.(field));
    data = NaN(numel(outcomes),numel(indices));
    for k = 1:numel(indices)
        config = saved.uniqueResults.Configuration(indices(k));
        for j = 1:numel(outcomes)
            selected = D.Configuration==config & D.(field)==outcomes(j);
            data(j,k) = mean(D.DeltaPSNR(selected),'omitnan');
        end
    end
    nexttile;
    bar(categorical(outcomes),data);
    xlabel(field); ylabel('Mean delta PSNR (dB)');
    legend(labels,'Location','best');
end
exportgraphics(fig,fullfile(folder,'model_severity_comparison.png'));
close(fig);
end
