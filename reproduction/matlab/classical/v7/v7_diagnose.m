function v7_diagnose()
[D,V,~,root,out]=v7_protocol();
writetable(D(:,["ID","SourceID","SceneID","Patch_X","Patch_Y"]),fullfile(out,'development','manifest.csv'));
writetable(V(:,["ID","SourceID","SceneID","Patch_X","Patch_Y","Previous_Classical_Pilot"]),fullfile(out,'validation','manifest.csv'));
base=v7_baselines(root);
names=["identity","fast_v1","global_v6","oracle_attenuation","oracle_amplification"];
p=cell(height(D)*numel(names),1); q=cell(height(D),1);
for k=1:height(D)
    X=im2double(imread(D.CorruptedPath(k))); Y=im2double(imread(D.CleanPath(k)));
    [A,~]=restore_moire_image(X,base{1}); [B,details]=restore_moire_image(X,base{2});
    rows={X,A,B,v7_oracle(X,Y,1),v7_oracle(X,Y,4)};
    input=custom_psnr(Y,X); inputSSIM=custom_ssim(Y,X);
    for j=1:numel(names)
        R=rows{j};
        p{(k-1)*numel(names)+j}=table(D.ID(k),D.SourceID(k),names(j),input,custom_psnr(Y,R)-input, ...
            custom_ssim(Y,R)-inputSSIM,custom_mse(Y,R),VariableNames={'ID','Source','Algorithm','InputPSNR','DeltaPSNR','DeltaSSIM','MSE'});
    end
    q{k}=describe(X,Y,details,D.ID(k));
end
writetable(vertcat(p{:}),fullfile(out,'oracle_analysis','oracle_analysis.csv'));
writetable(vertcat(q{:}),fullfile(out,'failure_diagnosis','spectral_diagnostics.csv'));
end

function T=describe(X,Y,details,id)
D=X-Y;
Z=custom_fftshift2(custom_image_fft(D,'vectorized'));
F=custom_fftshift2(custom_image_fft(Y,'vectorized'));
P=abs(Z).^2;
S=sum(P,3);
[n,m]=size(S);
[y,x]=ndgrid(((1:n)-floor(n/2)-1)/n,((1:m)-floor(m/2)-1)/m);
r=hypot(x,y); theta=mod(atan2(y,x),pi);
p=S(r>0)/max(sum(S(r>0)),eps);
entropy=-sum(p.*log(max(p,eps)))/log(numel(p));
energy=sum(S(r>0)); low=sum(S(r>0 & r<.08))/max(energy,eps); mid=sum(S(r>=.08 & r<.22))/max(energy,eps);
angles=discretize(theta,linspace(0,pi,9)); direction=zeros(1,8);
for j=1:8, direction(j)=sum(S(angles==j & r>0))/max(energy,eps); end
rgb=reshape(sum(P,[1 2]),1,3); rgb=rgb/max(sum(rgb),eps);
C=corrcoef(reshape(D,[],3)); cross=mean(C([2 3 6]),'omitnan');
chroma=mean((D-mean(D,3)).^2,'all')/max(mean(D.^2,'all'),eps);
Q=custom_fftshift2(custom_image_fft(D-mean(D,3),'vectorized')); Q=abs(Q).^2;
lowChroma=sum(Q(repmat(r>0&r<.08,1,1,3)))/max(sum(Q,'all'),eps);
offset=mean(D,[1 2]); dc=mean(offset.^2,'all')/max(mean(D.^2,'all'),eps);
v=std(reshape(D,64,4,64,4,3),0,[1 3 5]); variation=std(v(:))/max(mean(v(:)),eps);
g=mean(D,3); grad=mean(abs(diff(g,1,1)),'all')+mean(abs(diff(g,1,2)),'all');
s=svd(g-mean(g,'all'),'econ'); rank4=sum(s(1:4).^2)/max(sum(s.^2),eps);
a=g(1:2:end,1:2:end); b=g(2:2:end,1:2:end); c=g(1:2:end,2:2:end); d=g(2:2:end,2:2:end);
haar=sum([sum((a-b+c-d).^2,'all'),sum((a+b-c-d).^2,'all'),sum((a-b-c+d).^2,'all')])/max(4*sum(g.^2,'all'),eps);
depth=1-details.Mask; removal=depth.*details.OriginalSpectrum;
overlap=sum(sqrt(abs(F).^2.*P),'all')/max(norm(F(:))*norm(Z(:)),eps);
alignment=real(sum(removal.*conj(Z),'all'))/max(norm(removal(:))*norm(Z(:)),eps);
T=table(id,entropy,low,mid,1-low-mid,rgb(1),rgb(2),rgb(3),cross,chroma,lowChroma,dc,variation,grad,rank4,haar, ...
    max(direction),overlap,alignment,sum(details.PeakCount),VariableNames={'ID','SpectralEntropy','LowShare','MidShare','HighShare', ...
    'RedShare','GreenShare','BlueShare','ChannelCorrelation','ChromaShare','LowChromaShare','DCShare','LocalRmsCV','GradientL1', ...
    'Rank4Share','HaarDetailShare','DominantSectorShare','CleanSpectrumOverlap','V6CorrectionAlignment','V6Peaks'});
for j=1:8, T.("Sector"+j)=direction(j); end
end
