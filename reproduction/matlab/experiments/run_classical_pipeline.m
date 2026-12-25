function folder = run_classical_pipeline(profile,optimizationFile,resumeFolder)
% Run paired validation, ablations and a held-out evaluation with fixed settings.
setup();
if nargin < 1, profile = 'quick'; end
if nargin < 2, optimizationFile = ''; end
if nargin < 3, resumeFolder = ''; end
profile = validatestring(profile,{'quick','standard','full'});
folder = prepare_classical_experiment(profile,optimizationFile,resumeFolder);
frozen = load(fullfile(folder,'configuration.mat'));
dataset = frozen.dataset;
methods = frozen.methods;
ablations = frozen.ablations;
localGrid = frozen.localGrid;
optimizationFile = frozen.optimizationFile;
fprintf('Experiment directory: %s\n',folder);
[~,V] = benchmark_all_algorithms(fullfile(dataset,'validation'),"validation",methods,fullfile(folder,'validation'),profile);
S = table();
if strcmp(profile,'full')
    [~,S] = benchmark_all_algorithms(fullfile(dataset,'test'),"test",methods,fullfile(folder,'test'),profile);
end
run_ablation_pipeline(fullfile(folder,'ablation'),profile,ablations);
run_local_fft_benchmark(fullfile(folder,'local'),profile,localGrid);
export_classical_comparisons(folder);
write_report(folder,V,S,profile,optimizationFile);
end

function write_report(folder,V,S,profile,optimization)
file = fopen(fullfile(folder,'final_classical_report.md'),'w');
fprintf(file,'# Classical moiré restoration\n\nProfile %s. Dataset V2 pilot evaluation.\n\n',profile);
fprintf(file,'PSNR status threshold 0.001 dB. Frequency matching uses a two-bin tolerance, one to one, per channel and per conjugate pair.\n\n');
if strlength(optimization)>0, fprintf(file,'Validation optimisation `%s`.\n\n',optimization); end
print_split(file,V,'Validation');
if ~isempty(S), print_split(file,S,'Test with fixed configuration'); end
fprintf(file,'\nThe oracle filters use the true frequency centres only for the single, multi, color and off-bin models. The comparison on matched samples is in point_model_comparison.csv.\n');
fprintf(file,'\nComparing the circular point mask with the elliptical region mask also changes the region path. The point support experiment isolates region support within the elliptical family.\n');
fprintf(file,'\nNatural-image independence is at source level. Synthetic degradation variants are not independent sources. Local methods have no global point-detection metric. The working-memory column is the byte count of the stored detail structure.\n');
fclose(file);
end

function print_split(file,T,label)
fprintf(file,'## %s\n\n',label);
fprintf(file,'| Method | N | Sources | ΔPSNR dB | ΔSSIM | Degraded %% | Precision | Recall | F1 | Median ms |\n');
fprintf(file,'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for k = 1:height(T)
    fprintf(file,'| %s | %d | %d | %.3f | %.4f | %.2f | %.3f | %.3f | %.3f | %.2f |\n', ...
        T.Algorithm(k),T.N(k),T.SourceCount(k),T.MeanDeltaPSNR(k),T.MeanDeltaSSIM(k), ...
        T.DegradationRate(k),T.Precision(k),T.Recall(k),T.F1(k),T.MedianRuntime_ms(k));
end
end
