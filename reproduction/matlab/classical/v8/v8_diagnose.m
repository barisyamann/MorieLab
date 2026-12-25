function v8_diagnose()
[D,~,~,root]=v7_protocol();
out=fullfile(root,'outputs','classical_v8');
if ~isfolder(out), mkdir(out); end
writetable(D(:,["ID","SourceID","SceneID","Patch_X","Patch_Y"]),fullfile(out,'development_manifest.csv'));
energy=cell(height(D),1); details=energy; results=energy; sensitivity=energy;
cfg=jsondecode(fileread(fullfile(root,'outputs','classical_v7','final_report','final_v7_config.json')));
for j=1:height(D)
    X=im2double(imread(D.CorruptedPath(j))); Y=im2double(imread(D.CleanPath(j)));
    [names,R,p]=v8_oracle_suite(X,Y);
    record=D(j,["ID","SourceID","SceneID"]);
    delta=X-Y;
    bias=reshape(mean(delta,[1 2]),[],1);
    mse=reshape(mean(delta.^2,[1 2]),[],1);
    variance=reshape(mean((delta-mean(delta,[1 2])).^2,[1 2]),[],1);
    closure=abs(mse-variance-bias.^2);
    assert(max(closure)<1e-12);
    energy{j}=[repmat(record,3,1),table(["R";"G";"B"],bias,variance,mse,bias.^2,closure, ...
        VariableNames={'Channel','MeanResidual','CenteredMSE','MSE','DCEnergy','ClosureError'})];
    details{j}=[record,struct2table(p,AsArray=true),struct2table(v8_metrics(X,Y,true),AsArray=true)];
    innerRows=cell(numel(names),1);
    raw=inner(v8_metrics(X(6:end-5,6:end-5,:),Y(6:end-5,6:end-5,:),false));
    for k=1:numel(names)
        full=v8_metrics(R{k},Y,true);
        core=inner(v8_metrics(R{k}(6:end-5,6:end-5,:),Y(6:end-5,6:end-5,:),false));
        core.InnerDeltaPSNR=core.InnerPSNR-raw.InnerPSNR;
        core.InnerDeltaSSIM=core.InnerSSIM-raw.InnerSSIM;
        innerRows{k}=[record,table(names(k),VariableNames={'Algorithm'}), ...
            struct2table(full,AsArray=true),struct2table(core,AsArray=true)];
    end
    results{j}=vertcat(innerRows{:});
    checks={X,restore_moire_v7(X,cfg.B),restore_moire_v7(X,cfg.Final)};
    labels=["Identity","V7_B","V7_Final"];
    sample=cell(numel(checks),1);
    ref=Y(6:end-5,6:end-5,:);
    for k=1:numel(checks)
        A=checks{k};
        normal=v8_metrics(A,Y,false);
        core=inner(v8_metrics(A(6:end-5,6:end-5,:),ref,false));
        shifted=min(1,max(0,v8_shift(A,p.dx,p.dy)));
        comp=v8_metrics(shifted(6:end-5,6:end-5,:),ref,false);
        comp=rename(comp,"Aligned");
        sample{k}=[record,table(labels(k),VariableNames={'Algorithm'}), ...
            struct2table(normal,AsArray=true),struct2table(core,AsArray=true),struct2table(comp,AsArray=true)];
    end
    sensitivity{j}=vertcat(sample{:});
    fprintf('V8 diagnosis %d/%d\n',j,height(D));
end
writetable(vertcat(energy{:}),fullfile(out,'photometric_residual_channels.csv'));
writetable(vertcat(details{:}),fullfile(out,'photometric_residual_analysis.csv'));
writetable(vertcat(results{:}),fullfile(out,'photometric_oracle_per_patch.csv'));
writetable(vertcat(sensitivity{:}),fullfile(out,'metric_sensitivity.csv'));
end

function r=inner(m)
r=rename(m,"Inner");
end

function r=rename(m,prefix)
r=struct();
for name=string(fieldnames(m)).'
    r.(prefix+name)=m.(name);
end
end
