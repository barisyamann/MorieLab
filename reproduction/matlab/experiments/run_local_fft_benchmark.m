function folder = run_local_fft_benchmark(folder,profile,grid)
setup();
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin < 1 || strlength(folder)==0
    folder = create_experiment_directory(fullfile(root,'outputs','final'),'local');
end
if nargin < 2, profile = 'full'; end
if nargin < 3, [~,~,grid] = classical_experiment_methods(); end
[T,S] = benchmark_all_algorithms(fullfile(root,'data','synthetic_v2','validation'), ...
    "validation",grid,folder,profile);
writetable(T,fullfile(folder,'local_fft_benchmark.csv'));
S.BlockSize = strings(height(S),1);
S.Overlap = NaN(height(S),1);
for k = 1:height(S)
    method = grid([grid.Name]==S.Algorithm(k));
    S.BlockSize(k) = string(mat2str(method.Config.blockSize));
    S.Overlap(k) = method.Config.overlap;
end
writetable(S(S.Overlap==0.5,:),fullfile(folder,'block_size_optimization.csv'));
writetable(S(S.BlockSize=="64",:),fullfile(folder,'overlap_optimization.csv'));
writetable(summarize_paired(T(T.Model=="spatial",:),{'Algorithm','Model'}), ...
    fullfile(folder,'spatial_moire_comparison.csv'));
writetable(S(ismember(S.Algorithm,["local_64_50","local_multiscale"]),:), ...
    fullfile(folder,'local_multiscale_comparison.csv'));
fig = figure('Visible','off');
tiledlayout(fig,1,2);
nexttile; hold on
for overlap = [25 50 75]
    names = "local_"+[32;64;128]+"_"+overlap;
    [present,indices] = ismember(names,S.Algorithm);
    sizes = [32;64;128];
    plot(sizes(present),S.MeanDeltaPSNR(indices(present)),'-o','DisplayName',overlap+"%");
end
xlabel('Block size (pixels)'); ylabel('Mean delta PSNR (dB)'); legend('Location','best');
nexttile; hold on
for side = [32 64 128]
    overlap = [25;50;75];
    [present,indices] = ismember("local_"+side+"_"+overlap,S.Algorithm);
    plot(overlap(present),S.MedianRuntime_ms(indices(present)),'-o','DisplayName',side+" px");
end
xlabel('Overlap (%)'); ylabel('Median runtime (ms)'); legend('Location','best');
exportgraphics(fig,fullfile(folder,'local_parameter_comparison.png')); close(fig);
end
