function v8_benchmark()
[D,V,~,root]=v7_protocol();
out=fullfile(root,'outputs','classical_v8');
oracle=readtable(fullfile(out,'photometric_oracle_per_patch.csv'),TextType='string');
assert(height(oracle)==40*15);
effect=@(name)mean(oracle.InnerDeltaPSNR(oracle.Algorithm==name));
C=v8_configs();
% Predetermined scope based on paired oracle marginal headroom, not validation.
keepA=effect("O1_Offset")>=.5;
keepB=(effect("O8_Color_Amplification")-effect("O7_Color_Attenuation"))>=.04;
keepC=effect("O7_Color_Attenuation")-effect("O3_Color")>=.05;
families=["A","B","C"];
keep=ismember([C.family],families([keepA keepB keepC]));
C=C(keep);
assert(~isempty(C),'No measured oracle headroom for V8 pilot.');
cfg=jsondecode(fileread(fullfile(root,'outputs','classical_v7','final_report','final_v7_config.json')));
T=stage(D,C,cfg,false,fullfile(out,'development_metrics.csv'));
K=stage(D(1:4:end,:),C,cfg,true,fullfile(out,'development_clean.csv'));
H=history(T,K,C);
[~,best]=max(H.Score);
H.Selected=false(height(H),1); H.Selected(best)=true;
writetable(H,fullfile(out,'optimization_history.csv'));
eligible=H.MeanDeltaPSNR(best)>=.05 && H.MeanDeltaSSIM(best)>=-.001 && ...
    H.DegradedPct(best)<=15 && H.CleanSSIM(best)>=.98;
decision=struct('LowFrequencyGate',keepA,'AmplificationGate',keepB,'HybridGate',keepC, ...
    'Config',C(best),'ValidationGate',eligible,'CandidateCount',numel(C));
f=fopen(fullfile(out,'frozen_v8_candidate.json'),'w');
fprintf(f,'%s\n',jsonencode(decision,PrettyPrint=true));
fclose(f);
if eligible
    stage(V,C(best),cfg,false,fullfile(out,'validation_metrics.csv'));
end
end

function T=stage(D,C,cfg,clean,file)
folder=file+"_parts";
if ~isfolder(folder), mkdir(folder); end
key=string(jsonencode(C));
data=cell(height(D),1);
for j=1:height(D)
    part=fullfile(folder,D.ID(j)+".mat");
    if isfile(part)
        cache=load(part);
        assert(cache.key==key);
        data{j}=cache.block;
        continue
    end
    Y=im2double(imread(D.CleanPath(j)));
    X=Y;
    if ~clean, X=im2double(imread(D.CorruptedPath(j))); end
    names=["Identity","V7_B","V7_Final",[C.label]];
    input=v8_metrics(X,Y,false);
    rows=cell(numel(names),1);
    meta=D(j,["ID","SourceID","SceneID"]);
    for k=1:numel(names)
        start=tic;
        switch k
            case 1, R=X;
            case 2, R=restore_moire_v7(X,cfg.B);
            case 3, R=restore_moire_v7(X,cfg.Final);
            otherwise, R=restore_moire_v8(X,C(k-3));
        end
        seconds=toc(start);
        assert(isequal(size(R),size(Y)) && all(isfinite(R(:))) && min(R(:))>=0 && max(R(:))<=1);
        m=v8_metrics(R,Y,false);
        psnr=m.PSNR-input.PSNR;
        if isinf(m.PSNR) && isinf(input.PSNR), psnr=0; end
        rows{k}=[meta,table(names(k),input.PSNR,input.SSIM,psnr,m.SSIM-input.SSIM,seconds, ...
            max(abs(R(:)-X(:))),VariableNames={'Algorithm','InputPSNR','InputSSIM','DeltaPSNR','DeltaSSIM', ...
            'Runtime_s','MaxCorrection'}),struct2table(m,AsArray=true)];
    end
    block=vertcat(rows{:});
    tmp=part+".tmp";
    save(tmp,'key','block','-mat');
    movefile(tmp,part,'f');
    data{j}=block;
    if j==1 || mod(j,5)==0 || j==height(D), fprintf('%s %d/%d\n',file,j,height(D)); end
end
T=vertcat(data{:});
writetable(T,file);
end

function H=history(T,K,C)
rows=cell(numel(C),1);
for j=1:numel(C)
    name=C(j).label;
    A=T(T.Algorithm==name,:); B=K(K.Algorithm==name,:);
    avg=mean(A.DeltaPSNR); mid=median(A.DeltaPSNR); s=mean(A.DeltaSSIM);
    low=100*mean(A.DeltaPSNR<-.1); hi=100*mean(A.DeltaPSNR>.1);
    severe=100*mean(A.DeltaPSNR<-.5);
    t=median(A.Runtime_s);
    cleanPSNR=mean(min(80,B.PSNR)); cleanSSIM=mean(B.SSIM);
    score=avg+.25*mid+4*s-.004*low-.008*severe-4*max(0,.98-cleanSSIM) ...
        -.002*max(0,40-cleanPSNR)-.002*log1p(t);
    rows{j}=table(name,C(j).family,C(j).cap,avg,mid,s,hi,low,severe,cleanPSNR,cleanSSIM,t,score, ...
        string(jsonencode(C(j))),VariableNames={'Algorithm','Family','GainCap','MeanDeltaPSNR','MedianDeltaPSNR', ...
        'MeanDeltaSSIM','ImprovedPct','DegradedPct','SeverePct','CleanPSNR_Capped','CleanSSIM','MedianRuntime_s','Score','Configuration'});
end
H=vertcat(rows{:});
end
