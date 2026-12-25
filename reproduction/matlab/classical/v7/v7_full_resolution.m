function v7_full_resolution()
[~,V,~,root,out]=v7_protocol();
checks=readtable(fullfile(out,'final_report','acceptance_criteria.csv'),TextType='string');
methods=["V7_A","V7_B","V7_C","V7_D","V7_Final"];
pass=false(size(methods));
for i=1:numel(methods)
    a=checks(checks.Algorithm==methods(i),:);
    pass(i)=height(a)==8 && all(ismember(lower(string(a.MinimumPassed)),["true","1"]));
end
if ~any(pass), return, end
cfg=jsondecode(fileread(fullfile(out,'final_report','final_v7_config.json')));
names=["A","B","C","D","Final"];
manifest=readtable(fullfile(root,'data','real_v1','source_manifest.csv'),TextType='string');
sources=unique(V.SourceID);
sources=sources(round(linspace(1,numel(sources),5)));
T=manifest(ismember(manifest.SourceID,sources),:);
T.ID=T.SourceID;
T.CorruptedPath=T.Original_Source_File;
T.CleanPath=T.Original_Target_File;
T.Model=repmat("real",height(T),1);
T.Severity=repmat("unknown",height(T),1);
M=struct('name',"Identity",'kind',"identity",'config',[]);
for i=find(pass)
    M(end+1)=struct('name',methods(i),'kind',"v7",'config',cfg.(names(i)));
end
v7_run_stage(T,M,fullfile(out,'full_resolution','pilot.csv'),"full_resolution");
end
