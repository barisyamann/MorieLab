function v7_confidence_probe()
% Fixed exploratory alpha change on the selected single-branch candidate.
[~,V,~,~,out]=v7_protocol();
c=jsondecode(fileread(fullfile(out,'final_report','final_v7_config.json')));
if ~isempty(c.D.branches), return, end
guard=v7_default_config("D");
guard.branches=c.Final;
guard.label="standalone_alpha_probe";
m=struct('name',"Probe_gate",'kind',"v7",'config',guard);
T=v7_run_stage(V,m,fullfile(out,'ablations','confidence_probe_gated.csv'),"confidence");
raw=readtable(fullfile(out,'validation','per_patch_metrics.csv'),TextType='string');
raw=raw(raw.Algorithm=="V7_Final",:);
raw.Algorithm(:)="Probe_no_gate";
raw.Stage(:)="confidence";
for col=["Stage","ID","SourceID","SceneID","Model","Severity","PreviousPilot","Algorithm"]
    raw.(col)=string(raw.(col));
    T.(col)=string(T.(col));
end
writetable([T;raw],fullfile(out,'ablations','confidence_patch_metrics.csv'));
end
