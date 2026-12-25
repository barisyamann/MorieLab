function [D,V,S,root,out] = v7_protocol()
root=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
out=fullfile(root,'outputs','classical_v7');
realData=fullfile(root,'data','real_v1');
A=readtable(fullfile(realData,'train','metadata.csv'),TextType='string');
V=readtable(fullfile(realData,'validation','metadata.csv'),TextType='string');
assert(isempty(intersect(A.SceneID,V.SceneID)) && isempty(intersect(A.SourceID,V.SourceID)));
audit=readtable(fullfile(realData,'pair_integrity.csv'),TextType='string');
assert(height(audit)==311 && sum(ismember(lower(string(audit.Valid)),["true","1"]))==310,'Real V1 ledger changed.');
old=ismember(lower(string(A.Previous_Classical_Pilot)),["true","1"]);
groups=sort(unique(A.SourceID(old)));
groups=groups(round(linspace(1,numel(groups),10)));
D=A(ismember(A.SourceID,groups),:);
D=patches(D); V=patches(V);
assert(height(D)==40 && height(V)==244);
verify_frozen(D,fullfile(out,'development','manifest.csv'));
verify_frozen(V,fullfile(out,'validation','manifest.csv'));
D.CorruptedPath=fullfile(realData,'train','corrupted',D.ID+".png");
D.CleanPath=fullfile(realData,'train','clean',D.ID+".png");
V.CorruptedPath=fullfile(realData,'validation','corrupted',V.ID+".png");
V.CleanPath=fullfile(realData,'validation','clean',V.ID+".png");
folder=fullfile(root,'data','synthetic_v3','validation');
S=readtable(fullfile(folder,'metadata.csv'),TextType='string');
S.ID=compose("%06d",str2double(string(S.ID)));
S.SceneID=string(S.SourceID);
S.Previous_Classical_Pilot=repmat("false",height(S),1);
S.CorruptedPath=fullfile(folder,'corrupted',S.ID+".png");
S.CleanPath=fullfile(folder,'clean',S.ID+".png");
end

function T=patches(T)
keep=ismember([T.Patch_X,T.Patch_Y],[256 0;1280 256;512 512;1536 768],'rows');
T=sortrows(T(keep,:),["SourceID","Patch_Y","Patch_X"]);
end

function verify_frozen(rows,file)
if ~isfile(file), return, end
P=readtable(file,TextType='string');
fields=["ID","SourceID","SceneID","Patch_X","Patch_Y"];
assert(isequal(P(:,fields),rows(:,fields)),'Frozen V7 manifest differs: %s',file);
end
