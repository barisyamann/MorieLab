function T=v7_run_stage(T0,methods,file,stage)
% Atomic per-patch checkpoints. Any failed sample aborts with its identifier.
folder=file+"_parts";
if ~isfolder(folder), mkdir(folder); end
key=string(jsonencode(methods));
rows=cell(height(T0),1);
for k=1:height(T0)
    part=fullfile(folder,string(T0.ID(k))+".mat");
    if isfile(part)
        block=load(part);
        assert(block.key==key,'Checkpoint configuration differs for %s',T0.ID(k));
        rows{k}=block.row;
        continue
    end
    try
        Y=im2double(imread(T0.CleanPath(k)));
        X=Y;
        if stage~="clean", X=im2double(imread(T0.CorruptedPath(k))); end
        pin=custom_psnr(Y,X); sin=custom_ssim(Y,X);
        assert(isequal(size(X),size(Y)));
        result=cell(numel(methods),1);
        for j=1:numel(methods)
            m=methods(j);
            st=tic;
            switch m.kind
                case "identity"
                    R=X;
                case "baseline"
                    R=restore_moire_image(X,m.config);
                otherwise
                    R=restore_moire_v7(X,m.config);
            end
            timing=toc(st);
            assert(isequal(size(R),size(Y))&&all(isfinite(R(:)))&&all(R(:)>=0 & R(:)<=1));
            pout=custom_psnr(Y,R); sout=custom_ssim(Y,R);
            dp=pout-pin;
            if isinf(pout)&&isinf(pin), dp=0; end
            E=R-Y;
            chroma=v7_color(E,false);
            [gradient,edges,high]=detail_metrics(Y,R);
            result{j}=table(stage,string(T0.ID(k)),string(T0.SourceID(k)),string(T0.SceneID(k)), ...
                string(T0.Model(k)),string(T0.Severity(k)),string(T0.Previous_Classical_Pilot(k)), ...
                m.name,pin,pout,dp,sin,sout,sout-sin,mean(E.^2,'all'),mean(abs(E),'all'), ...
                sqrt(mean(chroma(:,:,2:3).^2,'all')),max(abs(E),[],'all'),timing,gradient,edges,high, ...
                max(abs(R-X),[],'all'),mean(abs(R-X),'all'), ...
                VariableNames={'Stage','ID','SourceID','SceneID','Model','Severity','PreviousPilot','Algorithm', ...
                'InputPSNR','OutputPSNR','DeltaPSNR','InputSSIM','OutputSSIM','DeltaSSIM','MSE','MAE', ...
                'ChromaRMSE','MaxError','Runtime_s','GradientRatio','EdgeRetention','HighFrequencyRatio', ...
                'MaxCorrection','MeanCorrection'});
        end
        row=vertcat(result{:});
        temporary=part+".tmp";
        save(temporary,'row','key','-mat');
        movefile(temporary,part,'f');
        rows{k}=row;
    catch err
        fprintf(2,'Stage %s stopped at %s\n',stage,string(T0.ID(k)));
        rethrow(err);
    end
    if k==1 || mod(k,10)==0 || k==height(T0)
        fprintf('%s %d/%d\n',stage,k,height(T0));
    end
end
T=vertcat(rows{:});
writetable(T,file);
end

function [gradient,edges,high]=detail_metrics(Y,R)
A=v7_color(Y,false); B=v7_color(R,false);
A=A(:,:,1); B=B(:,:,1);
g=@(Z) abs([diff(Z,1,1);zeros(1,size(Z,2))])+abs([diff(Z,1,2),zeros(size(Z,1),1)]);
a=g(A); b=g(B);
gradient=(sum(b,'all')+eps)/(sum(a,'all')+eps);
mask=a>max(.02,prctile(a(:),90));
edges=(sum(min(a(mask),b(mask)))+eps)/(sum(a(mask))+eps);
a=A-v7_smooth(A,1); b=B-v7_smooth(B,1);
high=(norm(b(:))+eps)/(norm(a(:))+eps);
end
