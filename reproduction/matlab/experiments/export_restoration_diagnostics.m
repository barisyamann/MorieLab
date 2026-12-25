function folder = export_restoration_diagnostics(dataset,folder)
% Export spectra and spatial diagnostics from one validation image per model family.
setup();
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin < 1, dataset = fullfile(root,'data','synthetic_v2','validation'); end
if nargin < 2, folder = create_experiment_directory(fullfile(root,'outputs','figures'),'restoration'); end
if ~isfolder(folder), mkdir(folder); end
M = readtable(fullfile(dataset,'metadata.csv'),TextType='string');
assert(all(M.Split=="validation"),'Diagnostic examples must come from validation.');
selection = ["offbin","spatial","localized","curved"];
for model = selection
    idx = find(M.Model==model & M.Severity=="moderate",1);
    if isempty(idx), continue; end
    id = compose("%06d",str2double(string(M.ID(idx))));
    G = load_image(fullfile(dataset,'corrupted',id+".png"));
    clean = load_image(fullfile(dataset,'clean',id+".png"));
    par = restoration_default_config('v5');
    [R,d] = restore_moire_image(G,par);
    A = d.Global.Analysis{1};
    fig = figure('Visible','off','Position',[100 100 1200 820]);
    tiledlayout(fig,3,4,'TileSpacing','compact','Padding','compact');
    show(clean,'Clean');
    show(G,'Corrupted');
    show(R,'Hybrid');
    show(sqrt(mean((R-clean).^2,3)),'Residual magnitude');
    show(A.LogMagnitude,'Log magnitude');
    show(A.Background,'Spectral background');
    show(A.RadialBackground,'Radial background');
    show(A.Score,'Normalized residual');
    hold on
    peaks = d.Global.DetectedPeaks{1};
    scatter([peaks.Column],[peaks.Row],26,'r','filled');
    show(d.Global.Mask(:,:,1),'Notch mask');
    show(d.Local.ConfidenceMap,'Local confidence');
    show(d.Local.ReconstructionWeights,'Overlap-add weights');
    show(d.FusionWeightMap,'Fusion weight');
    exportgraphics(fig,fullfile(folder,model+"_diagnostics.png"));
    close(fig);
    save(fullfile(folder,model+"_diagnostics.mat"),'id','par','R','d');
end
end

function show(values,label)
ax = nexttile;
if size(values,3)==3
    image(ax,values);
else
    imagesc(ax,values);
end
axis(ax,'image','off');
title(ax,label);
end
