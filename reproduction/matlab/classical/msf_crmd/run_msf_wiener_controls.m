function run_msf_wiener_controls()
% Reuse the fixed Phase 2 stripe, edge and clean control regions.
root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
audit = fullfile(root,'outputs','critical_audit','phase2');
out = fullfile(root,'outputs','msf_crmd','adaptive_wiener','controls');
if ~isfolder(out), mkdir(out); end
stripes = readtable(fullfile(audit,'v7_gaussian_matched_stripes.csv'),TextType='string');
edges = readtable(fullfile(audit,'v7_gaussian_natural_edges.csv'),TextType='string');
details = readtable(fullfile(audit,'v7_gaussian_clean_detail.csv'),TextType='string');
manifest = readtable(fullfile(root,'outputs','classical_v8','development_manifest.csv'),TextType='string');
full = readtable(fullfile(root,'data','real_full','train','metadata.csv'),TextType='string');
model = msf_crmd_load_model();
adaptive = msf_crmd_options('adaptive_wiener',true);
for source = unique(stripes.SourceID).'
    row = full(full.SourceID==source,:);
    X = im2double(imread(fullfile(root,'data','real_full',row.Corrupted_Path)));
    Y = im2double(imread(fullfile(root,'data','real_full',row.Clean_Path)));
    B = msf_crmd_restore(X,model);
    A = msf_crmd_restore(X,model,adaptive);
    keep = manifest(manifest.SourceID==source & ismember(manifest.ID,stripes.ID),:);
    for k = 1:height(keep)
        r = keep.Patch_Y(k)+(1:256);
        c = keep.Patch_X(k)+(1:256);
        input = X(r,c,:); reference = Y(r,c,:); baseline = B(r,c,:); candidate = A(r,c,:);
        save(fullfile(out,keep.ID(k)+"_stripe.mat"),'input','reference','baseline','candidate');
    end
    fprintf('stripe %s\n',source);
end
data = fullfile(root,'data','real_v1','train');
for set = ["edge","clean"]
    if set=="edge", ids=unique(edges.ID); else, ids=unique(details.ID); end
    for id = ids.'
        reference = im2double(imread(fullfile(data,'clean',id+".png")));
        input = reference;
        if set=="edge", input=im2double(imread(fullfile(data,'corrupted',id+".png"))); end
        baseline = msf_crmd_restore(input,model);
        candidate = msf_crmd_restore(input,model,adaptive);
        save(fullfile(out,id+"_"+set+".mat"),'input','reference','baseline','candidate');
    end
    fprintf('%s %d patches\n',set,numel(ids));
end
end
