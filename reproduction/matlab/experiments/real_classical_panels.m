function real_classical_panels(M,data,out,methods)
% Diagnostic mosaics generated after the blind measurements.
file=fullfile(out,'patch_benchmark','per_patch_metrics.csv');
T=readtable(file,TextType='string');
globalName="v6_statistical_reconstruction";
P=T(T.Algorithm==globalName & T.Status=="ok",:);
assert(~isempty(P),'Complete patch evaluation first.');
summary=groupsummary(T(T.Status=="ok" & ~ismember(T.Algorithm,["identity","fast_v1",globalName]),:), ...
    "Algorithm","mean","DeltaPSNR");
[~,best]=max(summary.mean_DeltaPSNR);
names=["fast_v1",globalName,summary.Algorithm(best)];
methods=methods(arrayfun(@(name)find([methods.Name]==name,1),names));
high=sortrows(P,"DeltaPSNR","descend");
low=sortrows(P,"DeltaPSNR","ascend");
[~,i]=unique(high.SourceID,'stable'); high=high(i(1:min(10,end)),:);
[~,i]=unique(low.SourceID,'stable'); low=low(i(1:min(10,end)),:);
high.Group=repmat("best",height(high),1); low.Group=repmat("worst",height(low),1);
selection=[high;low];
failure=fullfile(out,'failure_analysis'); frequency=fullfile(out,'frequency_analysis');
if ~isfolder(failure), mkdir(failure); end
if ~isfolder(frequency), mkdir(frequency); end
writetable(selection,fullfile(failure,'selected_cases.csv'));
records=cell(0,1);
descriptors=cell(0,1);
for i=1:height(selection)
    id=selection.ID(i); row=M(M.ID==id,:);
    assert(isscalar(row.ID),'Patch ID is ambiguous.');
    X=im2double(imread(fullfile(data,'patches_256','corrupted',id+".png")));
    Y=im2double(imread(fullfile(data,'patches_256','clean',id+".png")));
    restored=cell(1,3); details=cell(1,3); mask=cell(1,3); err=cell(1,3);
    for j=1:3
        [restored{j},details{j}]=restore_moire_image(X,methods(j).Config);
        mask{j}=display_mask(details{j}.Mask,256);
        err{j}=grayrgb(min(mean(abs(restored{j}-Y),3)/0.20,1));
        records{end+1,1}=table(selection.Group(i),id,methods(j).Name,custom_psnr(Y,restored{j}), ...
            custom_ssim(Y,restored{j}),VariableNames={'Group','ID','Algorithm','PSNR','SSIM'});
    end
    key=selection.Group(i)+"_"+id;
    imwrite([Y,X,restored{1},restored{2},restored{3};zeros(size(X)),zeros(size(X)),err{:}; ...
        zeros(size(X)),zeros(size(X)),mask{:}], ...
        fullfile(failure,key+".png"));
    if i<=3 || i>height(selection)-3
        d=details{2};
        F=custom_fftshift2(custom_image_fft(X,'vectorized'));
        G=custom_fftshift2(custom_image_fft(Y,'vectorized'));
        E=abs(F-G).^2;
        [~,~,~,~,radius]=custom_frequency_grid(size(X,1),size(X,2));
        for channel=1:3
            raw=log1p(abs(F(:,:,channel)));
            reference=log1p(abs(G(:,:,channel)));
            filtered=log1p(abs(d.FilteredSpectrum(:,:,channel)));
            limit=max([raw(:);reference(:);filtered(:);eps]);
            cleanSpec=grayrgb(reference/limit);
            inputSpec=grayrgb(raw/limit);
            peaks=overlay_peaks(inputSpec,d.DetectedPeaks{channel});
            H=grayrgb(min(max(d.Mask(:,:,channel),0),1));
            removed=grayrgb(min(abs(X(:,:,channel)-restored{2}(:,:,channel))/0.20,1));
            difference=grayrgb(min(abs(Y(:,:,channel)-restored{2}(:,:,channel))/0.20,1));
            imwrite([X,Y,inputSpec,cleanSpec,peaks;H,grayrgb(filtered/limit),restored{2},removed,difference], ...
                fullfile(frequency,key+"_RGB"+channel+".png"));
            energy=E(:,:,channel);
            total=sum(energy(radius>0));
            ranked=sort(energy(radius>0),'descend');
            descriptors{end+1,1}=table(key,channel,sum(energy(radius>0 & radius<0.05))/max(total,eps), ...
                sum(ranked(1:16))/max(total,eps),numel(d.DetectedPeaks{channel}), ...
                mean(d.Mask(:,:,channel)<1-1e-9,'all'), ...
                VariableNames={'Example','RGBChannel','LowFrequencyDifferenceEnergy','Top16DifferenceEnergy','DetectedPeaks','MaskSuppressionRatio'});
        end
    end
end
writetable(vertcat(records{:}),fullfile(failure,'panel_scores.csv'));
writetable(vertcat(descriptors{:}),fullfile(frequency,'frequency_descriptors.csv'));
compare_spectral_spread(M,data,frequency);
% A spread of clean examples makes residual reference artefacts visible.
cleanPanel=fullfile(out,'clean_preservation','representatives');
if ~isfolder(cleanPanel), mkdir(cleanPanel); end
[~,first]=unique(M.SourceID,'stable');
for k=first(round(linspace(1,numel(first),min(6,numel(first)))))'
    id=M.ID(k);
    Y=im2double(imread(fullfile(data,'patches_256','clean',id+".png")));
    [a,da]=restore_moire_image(Y,methods(1).Config);
    [b,db]=restore_moire_image(Y,methods(2).Config);
    imwrite([Y,a,b;zeros(size(Y)),grayrgb(min(mean(abs(Y-a),3)/.04,1)), ...
        grayrgb(min(mean(abs(Y-b),3)/.04,1));zeros(size(Y)),display_mask(da.Mask,256),display_mask(db.Mask,256)], ...
        fullfile(cleanPanel,id+".png"));
end
end

function compare_spectral_spread(M,data,folder)
% Fixed coverage sample used for descriptive spectra, after benchmark decisions.
real=M(round(linspace(1,height(M),24)),:);
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
synthetic=fullfile(root,'data','synthetic_v3','test');
S=readtable(fullfile(synthetic,'metadata.csv'),TextType='string');
[~,take]=unique(S(:,["Model","Severity"]),'stable');
S=S(take,:);
rows=cell(height(real)+height(S),1);
for k=1:height(real)
    id=real.ID(k);
    X=im2double(imread(fullfile(data,'patches_256','corrupted',id+".png")));
    Y=im2double(imread(fullfile(data,'patches_256','clean',id+".png")));
    rows{k}=spectral_descriptors(X,Y,"FHDMi",id,"real","unknown");
end
for k=1:height(S)
    id=compose("%06d",str2double(string(S.ID(k))));
    X=im2double(imread(fullfile(synthetic,'corrupted',id+".png")));
    Y=im2double(imread(fullfile(synthetic,'clean',id+".png")));
    rows{height(real)+k}=spectral_descriptors(X,Y,"Synthetic V3",id,S.Model(k),S.Severity(k));
end
writetable(vertcat(rows{:}),fullfile(folder,'synthetic_real_spectrum_sample.csv'));
end

function T=spectral_descriptors(X,Y,dataset,id,model,severity)
residual=X-Y;
F=custom_fftshift2(custom_image_fft(residual,'vectorized'));
energy=sum(abs(F).^2,3);
[~,~,~,~,radius]=custom_frequency_grid(size(X,1),size(X,2));
total=sum(energy(radius>0));
ranked=sort(energy(radius>0),'descend');
local=zeros(16,1);
for block=1:16
    [r,c]=ind2sub([4,4],block);
    tile=residual((r-1)*64+(1:64),(c-1)*64+(1:64),:);
    local(block)=sqrt(mean(tile.^2,'all'));
end
low=sum(energy(radius>0 & radius<0.05))/max(total,eps);
share=sum(ranked(1:16))/max(total,eps);
vary=std(local)/max(mean(local),eps);
chroma=mean((residual-mean(residual,3)).^2,'all')/max(mean(residual.^2,'all'),eps);
T=table(dataset,id,model,severity,low,share,vary,chroma, ...
    VariableNames={'Dataset','ID','Model','Severity','LowFrequencyShare','Top16Share','LocalRmsCV','ChromaticShare'});
end

function image=display_mask(H,n)
if isempty(H), image=zeros(n,n,3); else, image=grayrgb(min(max(mean(H,3),0),1)); end
end

function image=grayrgb(I)
image=repmat(I,1,1,3);
end

function image=overlay_peaks(image,peaks)
for index=1:numel(peaks)
    p=peaks(index);
    x=round(p.Column); y=round(p.Row);
    rows=max(1,y-4):min(size(image,1),y+4);
    cols=max(1,x-4):min(size(image,2),x+4);
    if x>=1 && x<=size(image,2) && y>=1 && y<=size(image,1)
        image(rows,x,1)=1; image(y,cols,1)=1;
        image(rows,x,2:3)=0; image(y,cols,2:3)=0;
    end
end
end
