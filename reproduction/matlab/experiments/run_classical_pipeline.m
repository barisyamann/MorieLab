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
fprintf(file,'# Klasik Moiré restorasyonu\n\nProfil %s. Dataset V2 pilot değerlendirmesi.\n\n',profile);
fprintf(file,'PSNR durum eşiği 0.001 dB. Frekans eşleştirmesi iki bin toleranslı, bire bir, kanal başına eşlenik çift bazında.\n\n');
if strlength(optimization)>0, fprintf(file,'Validation optimizasyonu `%s`.\n\n',optimization); end
print_split(file,V,'Validation');
if ~isempty(S), print_split(file,S,'Sabit konfigürasyonla test'); end
fprintf(file,'\nOracle filtreleri yalnızca single, multi, color ve off-bin modellerinde gerçek frekans merkezlerini kullanır. Eş örneklerdeki karşılaştırma point_model_comparison.csv dosyasındadır.\n');
fprintf(file,'\nDairesel nokta maskesiyle eliptik bölge maskesinin karşılaştırması bölge yolunu da değiştirir. Point support deneyi eliptik aile içinde bölge desteğini izole eder.\n');
fprintf(file,'\nDoğal görüntü bağımsızlığı kaynak düzeyindedir. Sentetik bozunum varyantları bağımsız kaynaklar değildir. Yerel yöntemlerde global nokta tespit metriği yoktur. Çalışma belleği sütunu saklanan ayrıntı yapısının bayt sayısıdır.\n');
fclose(file);
end

function print_split(file,T,label)
fprintf(file,'## %s\n\n',label);
fprintf(file,'| Yöntem | N | Kaynak | ΔPSNR dB | ΔSSIM | Bozulan %% | Precision | Recall | F1 | Medyan ms |\n');
fprintf(file,'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n');
for k = 1:height(T)
    fprintf(file,'| %s | %d | %d | %.3f | %.4f | %.2f | %.3f | %.3f | %.3f | %.2f |\n', ...
        T.Algorithm(k),T.N(k),T.SourceCount(k),T.MeanDeltaPSNR(k),T.MeanDeltaSSIM(k), ...
        T.DegradationRate(k),T.Precision(k),T.Recall(k),T.F1(k),T.MedianRuntime_ms(k));
end
end
