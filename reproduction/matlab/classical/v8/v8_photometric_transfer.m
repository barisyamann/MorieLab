function v8_photometric_transfer()
% Paired calibration diagnostic across crops within a source. No blind call.
[D,~,~,root]=v7_protocol();
out=fullfile(root,'outputs','classical_v8');
groups=unique(D.SourceID,'stable');
records=cell(height(D),1);
pos=0;
for group=groups.'
    S=D(D.SourceID==group,:);
    X=cell(height(S),1); Y=X;
    for k=1:height(S)
        a=im2double(imread(S.CorruptedPath(k))); b=im2double(imread(S.CleanPath(k)));
        X{k}=a(6:end-5,6:end-5,:); Y{k}=b(6:end-5,6:end-5,:);
    end
    for k=1:height(S)
        train=setdiff(1:height(S),k);
        A=cat(1,X{train}); B=cat(1,Y{train});
        ma=mean(A,[1 2]); mb=mean(B,[1 2]);
        p=A-ma;
        slope=min(3,max(.25,sum(p.*(B-mb),[1 2])./max(sum(p.^2,[1 2]),1e-12)));
        offset=mb-ma;
        holdout=X{k}; target=Y{k};
        oracleBias=mean(target-holdout,[1 2]);
        R1=min(1,max(0,holdout+offset));
        R2=min(1,max(0,holdout.*slope+mb-ma.*slope));
        reference=custom_psnr(target,holdout);
        loss=offset-oracleBias;
        pos=pos+1;
        records{pos}=[S(k,["ID","SourceID","SceneID"]),table(custom_psnr(target,R1)-reference, ...
            custom_psnr(target,R2)-reference,sqrt(mean(loss.^2,'all')), ...
            VariableNames={'HeldCropOffsetDeltaPSNR','HeldCropAffineDeltaPSNR','OffsetTransferRMSE'})];
    end
end
writetable(vertcat(records{:}),fullfile(out,'photometric_transfer_diagnostics.csv'));
end
