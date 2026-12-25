function reproduce_benchmark(stage)
% Frozen classical methods on the local FHDMi pilot. Prepare it with python/prepare_real_classical.py.
if nargin==0, stage="all"; end
stage=string(stage);
if stage=="followup"
    for next = ["panels","full","clean","tests"]
        fprintf('Starting %s\n',next);
        try
            reproduce_benchmark(next);
        catch ex
            fprintf(2,'Stage %s failed\n%s\n',next,getReport(ex,'extended','hyperlinks','off'));
        end
    end
    return
end
setup;
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
out = fullfile(root,'outputs','real_classical_benchmark_v1');
data = fullfile(root,'data','real_v1_pilot');
frozen = load(fullfile(root,'outputs','classical_v6','final_v6_Jrt3tR','configuration.mat'));
methods = frozen.validationMethods;
[~,ix] = unique([methods.Name],'stable');
methods = methods(ix);
assert(numel(methods)==10,'Expected ten frozen classical methods.');
M = load_manifest(data,"patches_256");
F = load_manifest(data,"full_resolution");
ids = sort(unique(M.PairID));
if any(stage==["all","smoke"])
    selected = ids(round(linspace(1,numel(ids),min(5,numel(ids)))));
    S = M(ismember(M.PairID,selected) & ismember(M.Patch_Number,[1 3 6 8]),:);
    D = run_stage(S,data,"patches_256",out,"smoke_tests",methods,false,true);
    assert(all(D.Status=="ok"),'Smoke test failed. Inspect smoke_tests/per_patch_metrics.csv.');
end
if any(stage==["all","patch"])
    require_smoke(out);
    run_stage(M,data,"patches_256",out,"patch_benchmark",methods,false,false);
end
if any(stage==["all","panels"])
    real_classical_panels(M,data,out,methods);
end
if any(stage==["all","full"])
    require_smoke(out);
    selectedMethods = methods(ismember([methods.Name],["fast_v1","v6_statistical_reconstruction"]));
    pilot = F(round(height(F)/2),:);
    P = run_stage(pilot,data,"full_resolution",out,"full_resolution_pilot",selectedMethods,false,false);
    assert(all(P.Status=="ok"),'Full-resolution pilot failed.');
    budget = max(1,min(height(F),floor(900/max(sum(P.Runtime_ms)/1000,eps))));
    if budget == 1
        at = round(height(F)/2);
    else
        at = round(linspace(1,height(F),budget));
    end
    writetable(P(:,["ID","Algorithm","FFTWidth","FFTHeight","Runtime_ms"]), ...
        fullfile(out,'full_resolution_pilot','timing_budget.csv'));
    writetable(F(at,["ID","SourceID"]),fullfile(out,'full_resolution_pilot','chosen_sources.csv'));
    run_stage(F(at,:),data,"full_resolution",out,"full_resolution_benchmark",selectedMethods,false,false);
end
if any(stage==["all","clean"])
    require_smoke(out);
    % One native-size crop per exact decoded clean scene, matching the patch protocol.
    [~,first] = unique(M.SourceID,'stable');
    run_stage(M(first,:),data,"patches_256",out,"clean_preservation",methods,true,false);
end
if any(stage==["all","tests"])
    T = runtests(fullfile(root,'matlab','tests'),IncludeSubfolders=true);
    D = table(string({T.Name})',[T.Passed]',[T.Failed]',[T.Incomplete]',[T.Duration]', ...
        VariableNames={'Name','Passed','Failed','Incomplete','Seconds'});
    mkdir(fullfile(out,'final_report'));
    writetable(D,fullfile(out,'final_report','unit_test_report.csv'));
    file = fopen(fullfile(out,'final_report','unit_test_summary.txt'),'w');
    fprintf(file,'Total %d | Passed %d | Failed %d | Incomplete %d\n',height(D),sum(D.Passed),sum(D.Failed),sum(D.Incomplete));
    fclose(file);
    assert(all(D.Passed),'One or more MATLAB tests failed.');
end
end

function M = load_manifest(data,split)
options = detectImportOptions(fullfile(data,split,'metadata.csv'),TextType='string');
options = setvartype(options,["ID","PairID","SourceID"],"string");
M = readtable(fullfile(data,split,'metadata.csv'),options);
end

function require_smoke(out)
p = fullfile(out,'smoke_tests','per_patch_metrics.csv');
assert(isfile(p),'Complete smoke test first.');
T = readtable(p,TextType='string');
assert(all(T.Status=="ok"),'Smoke test has technical errors.');
end

function T = run_stage(M,data,split,out,label,methods,cleanOnly,smoke)
folder = fullfile(out,label);
cache = fullfile(folder,'checkpoints');
if ~isfolder(cache), mkdir(cache); end
files = strings(height(M),1);
full = split=="full_resolution";
warm = im2double(imread(fullfile(data,split,'corrupted',M.ID(1)+".png")));
if full
    warm = warm(1:256,1:256,:);
end
for method = methods
    restore_moire_image(warm,method.Config);
end
clear warm
for i=1:height(M)
    id = M.ID(i);
    file = fullfile(cache,id+".csv");
    files(i) = file;
    if isfile(file), continue; end
    Y = im2double(imread(fullfile(data,split,'clean',id+".png")));
    if cleanOnly, X=Y; else, X=im2double(imread(fullfile(data,split,'corrupted',id+".png"))); end
    assert(isequal(size(X),size(Y)));
    before = [custom_mse(Y,X),custom_psnr(Y,X),custom_ssim(Y,X)];
    W = X;
    if full, W=reflect_to_radix2(X); end
    rows = cell(numel(methods),1);
    for j=1:numel(methods)
        method = methods(j);
        row = struct('ID',id,'PairID',M.PairID(i),'SourceID',M.SourceID(i),'Algorithm',method.Name, ...
            'AlignmentStatus',M.AlignmentStatus(i),'Status',"ok",'Error',"", ...
            'Width',size(X,2),'Height',size(X,1),'FFTWidth',size(W,2),'FFTHeight',size(W,1), ...
            'InputMSE',before(1),'InputPSNR',before(2),'InputSSIM',before(3));
        fields = ["OutputMSE","OutputPSNR","OutputSSIM","DeltaPSNR","DeltaSSIM","MAE","MaxPixelError", ...
            "MeanColorDeviation","Runtime_ms","Fourier_ms","Detection_ms","Mask_ms","Filtering_ms", ...
            "IFFT_ms","PeakCount","MaskSuppressionRatio","MeanAttenuation","MaxAttenuation", ...
            "ClippingRatio","ImaginaryResidual","WorkingDetailBytes"];
        for field=fields, row.(field)=NaN; end
        try
            timer = tic;
            [R,d] = restore_moire_image(W,method.Config);
            row.Runtime_ms = 1000*toc(timer);
            assert(isequal(size(R),size(W)) && isreal(R) && all(isfinite(R(:))) && ...
                min(R,[],'all')>=0 && max(R,[],'all')<=1,'Output shape, range or finiteness check failed.');
            if ~isempty(d.Mask)
                assert(isequal(size(d.Mask),size(W)) && all(isfinite(d.Mask(:))) && isreal(d.Mask), ...
                    'Unexpected spectral mask.');
                attenuation = max(0,1-d.Mask);
                row.MaskSuppressionRatio = mean(attenuation(:)>1e-9);
                row.MeanAttenuation = mean(attenuation(:));
                row.MaxAttenuation = max(attenuation(:));
                clear attenuation
            end
            if ~isempty(d.PeakCount), row.PeakCount=sum(d.PeakCount(:)); end
            row.ImaginaryResidual=d.ImaginaryResidual;
            assert(isnan(row.ImaginaryResidual) || row.ImaginaryResidual < 1e-6,'Unexpected imaginary residual.');
            row.ClippingRatio=d.ClippingRatio;
            row.Fourier_ms=1000*d.FourierTime; row.Detection_ms=1000*d.DetectionTime;
            row.Mask_ms=1000*d.MaskGenerationTime; row.Filtering_ms=1000*d.FilteringTime;
            row.IFFT_ms=1000*d.ReconstructionTime;
            state=whos('d'); row.WorkingDetailBytes=state.bytes;
            clear d
            R=R(1:size(X,1),1:size(X,2),:);
            row.OutputMSE=custom_mse(Y,R); row.OutputPSNR=custom_psnr(Y,R); row.OutputSSIM=custom_ssim(Y,R);
            row.DeltaPSNR=row.OutputPSNR-row.InputPSNR;
            if isequal(R,X), row.DeltaPSNR=0; end
            row.DeltaSSIM=row.OutputSSIM-row.InputSSIM;
            row.MAE=mean(abs(R(:)-Y(:))); row.MaxPixelError=max(abs(R(:)-Y(:)));
            row.MeanColorDeviation=mean(abs(mean(R-Y,[1 2])),'all');
            assert(isfinite(row.OutputSSIM) && isfinite(row.MAE) && ~isnan(row.DeltaPSNR),'Invalid metrics.');
            if smoke && i==1
                imwrite(R,fullfile(folder,id+"_"+method.Name+".png"));
            end
            clear R
        catch err
            row.Status="error"; row.Error=string(getReport(err,'basic','hyperlinks','off'));
            fprintf(2,'%s %s %s\n',id,method.Name,err.message);
        end
        rows{j}=struct2table(row,AsArray=true);
    end
    temp=fullfile(cache,id+".partial.csv");
    writetable(vertcat(rows{:}),temp);
    movefile(temp,file,'f');
    if mod(i,5)==0 || i==1 || i==height(M), fprintf('%s %d/%d %s\n',label,i,height(M),id); end
end
tables = cellfun(@read_cache,cellstr(files),UniformOutput=false);
T = vertcat(tables{:});
if full, name="per_image_metrics.csv"; else, name="per_patch_metrics.csv"; end
writetable(T,fullfile(folder,name));
end

function T = read_cache(file)
options = detectImportOptions(file,TextType='string');
options=setvartype(options,["ID","PairID","SourceID","Algorithm","AlignmentStatus","Status","Error"],"string");
numbers=setdiff(options.VariableNames,["ID","PairID","SourceID","Algorithm","AlignmentStatus","Status","Error"]);
options=setvartype(options,numbers,"double");
T=readtable(file,options);
end

function Y = reflect_to_radix2(X)
Y=X(reflected(size(X,1)),reflected(size(X,2)),:);
end

function ids = reflected(n)
if n==1, ids=1; return; end
p=2*(n-1);
ids=mod(0:2^nextpow2(n)-1,p);
ids=min(ids,p-ids)+1;
end
