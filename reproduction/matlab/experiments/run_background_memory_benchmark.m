function folder = run_background_memory_benchmark()
setup();
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
folder = create_experiment_directory(fullfile(root,'outputs','results'),'spectral_background');
seed = 42;
state = rng;
cleanup = onCleanup(@()rng(state));
rng(seed,'twister');
native = exist('spectral_median_mex','file')==3;
rows = struct([]);
for n = [64 128 256]
    L = log1p(100*rand(n));
    for w = [3 7 15]
        legacy = estimate_spectral_background(L,w);
        batch = max(1,floor(2^18/w^2));
        handles = {@()estimate_spectral_background(L,w), ...
            @()estimate_spectral_background_optimized(L,w,false)};
        methods = ["legacy","tiled"];
        estimated = [8*n^2*w^2,16*min(n^2,batch)*w^2+8*n^2];
        if native
            methods(end+1) = "native";
            handles{end+1} = @()estimate_spectral_background_optimized(L,w);
            % Sample structs, ranks, hierarchy and image-sized output.
            estimated(end+1) = ceil((16+8+4*16/15+8)*n^2);
        end
        for k = 1:numel(handles)
            fn = handles{k};
            assert(isequal(fn(),legacy),'Periodic median equivalence failed.');
            times = zeros(5,1);
            for repetition = 1:numel(times)
                t = tic; fn(); times(repetition) = 1000*toc(t);
            end
            row = struct('Side',n,'Window',w,'Method',methods(k), ...
                'Median_ms',median(times),'Std_ms',std(times), ...
                'Min_ms',min(times),'Max_ms',max(times),'ApproximateWorkingBytes',estimated(k));
            if isempty(rows), rows = row; else, rows(end+1) = row; end
        end
    end
end
T = struct2table(rows);
writetable(T,fullfile(folder,'memory_benchmark.csv'));
save(fullfile(folder,'measurements.mat'),'T','native','seed');
fig = figure('Visible','off');
tiledlayout(fig,1,2);
for field = ["Median_ms","ApproximateWorkingBytes"]
    nexttile; hold on
    for method = unique(T.Method)'
        selected = T.Side==256 & T.Method==method;
        plot(T.Window(selected),T.(field)(selected),'-o','DisplayName',method);
    end
    xlabel('Periodic window width'); ylabel(field,'Interpreter','none');
    legend('Location','best');
end
exportgraphics(fig,fullfile(folder,'background_performance.png')); close(fig);
end
