function folder = run_fft_optimization_benchmark(profile)
setup();
if nargin < 1, profile = 'full'; end
profile = validatestring(profile,{'quick','standard','full'});
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
folder = create_experiment_directory(fullfile(root,'outputs','results'),'fourier');
seed = 42;
old = rng;
cleanup = onCleanup(@()rng(old));
rng(seed,'twister');
lengths = 2.^(4:13);
sides = 2.^(6:10);
repeats = 5;
if strcmp(profile,'quick'), lengths = [64 256]; sides = [64 128]; repeats = 3; end
if strcmp(profile,'standard'), lengths = lengths(1:8); sides = sides(1:4); end
save(fullfile(folder,'configuration.mat'),'profile','seed','lengths','sides','repeats');
one = struct([]);
two = struct([]);
for n = lengths
    x = randn(n,1)+1i*randn(n,1);
    truth = fft(x);
    methods = {@custom_fft,@custom_fft_iterative,@custom_fft_cached,@custom_fft_vectorized,@fft};
    names = ["recursive","iterative","cached","vectorized","MATLAB"];
    if n<=256, methods{end+1} = @custom_dft; names(end+1) = "DFT"; end
    for k = 1:numel(methods)
        fn = methods{k};
        one = append(one,measure(n,1,names(k),x,truth,fn, ...
            @(F)conj(fn(conj(F)))/n,repeats));
    end
end
for n = sides
    x = randn(n)+1i*randn(n);
    truth = fft2(x);
    names = ["iterative","recursive","cached","vectorized","MATLAB"];
    for name = names
        if name=="MATLAB"
            fn = @fft2; inv = @ifft2;
        else
            fn = @(X)custom_fft2(X,name);
            inv = @(F)custom_ifft2(F,name);
        end
        two = append(two,measure(n,n,name,x,truth,fn,inv,repeats));
    end
    fprintf('Fourier benchmark %d x %d complete\n',n,n);
end
T1 = speedups(struct2table(one));
T2 = speedups(struct2table(two));
writetable(T1,fullfile(folder,'fft_optimization_benchmark.csv'));
writetable(T2,fullfile(folder,'fft2_optimization_benchmark.csv'));
accuracy = [T1;T2];
writetable(accuracy(:,{'Rows','Columns','Method','MaxError','RMSE','ReconstructionError'}), ...
    fullfile(folder,'fft_accuracy_comparison.csv'));
writetable(accuracy(:,{'Rows','Columns','Method','EstimatedWorkingBytes'}), ...
    fullfile(folder,'memory_benchmark.csv'));
A = adaptive_runtime(root,repeats);
writetable(A,fullfile(folder,'adaptive_runtime_comparison.csv'));
save(fullfile(folder,'measurements.mat'),'T1','T2','A');
plot_fourier(T1,'Median_ms','Runtime (ms)',fullfile(folder,'fft_runtime_comparison.png'));
plot_fourier(T1,'Speedup','Iterative / method runtime',fullfile(folder,'fft_speedup.png'));
plot_fourier(T1,'MaxError','Maximum absolute error',fullfile(folder,'fft_accuracy.png'));
plot_fourier(T2,'Median_ms','Runtime (ms)',fullfile(folder,'fft2_scalability.png'));
fig = figure('Visible','off');
boxchart(categorical(A.Method),A.Runtime_ms);
ylabel('Runtime (ms)');
exportgraphics(fig,fullfile(folder,'adaptive_runtime_comparison.png')); close(fig);
end

function row = measure(M,N,name,x,truth,fn,inv,repeats)
cached = any(name==["cached","vectorized"]);
cacheHit = NaN;
bytes = NaN;
if any(name==["iterative","recursive","DFT"]), bytes = 16*(3*M*N+2*max(M,N)); end
if cached
    clear_fourier_cache();
    [~,first] = custom_fft_plan(M);
    [plan,second] = custom_fft_plan(M);
    cacheHit = double(second);
    cacheMiss = double(~first);
    info = whos('plan');
    bytes = 16*numel(x)*(4+double(N>1))+info.bytes;
else
    cacheMiss = NaN;
end
F = fn(x);
assert(isequal(size(F),size(truth)) || isvector(F) && numel(F)==numel(truth), ...
    'Unexpected transform result size.');
F = reshape(F,size(truth));
duration = zeros(repeats,1);
for k = 1:repeats
    t = tic; fn(x); duration(k) = 1000*toc(t);
end
err = abs(F-truth);
R = reshape(inv(F),size(x));
row = struct('Rows',M,'Columns',N,'Method',name, ...
    'Median_ms',median(duration),'Std_ms',std(duration),'Min_ms',min(duration), ...
    'Max_ms',max(duration),'MaxError',max(err(:)),'RMSE',sqrt(mean(err(:).^2)), ...
    'ReconstructionError',max(abs(R(:)-x(:))),'EstimatedWorkingBytes',bytes, ...
    'PlanProbeHit',cacheHit,'PlanProbeMiss',cacheMiss,'Repeats',repeats);
assert(row.MaxError <= 1e-9*max(1,max(abs(truth(:)))) && row.ReconstructionError<1e-9, ...
    'Fourier accuracy tolerance exceeded for %s (%d x %d).',name,M,N);
end

function T = speedups(T)
T.Speedup = zeros(height(T),1);
for k = 1:height(T)
    baseline = T.Method=="iterative" & T.Rows==T.Rows(k) & T.Columns==T.Columns(k);
    T.Speedup(k) = T.Median_ms(baseline)/T.Median_ms(k);
end
end

function S = append(S,row)
if isempty(S), S = row; else, S(end+1) = row; end
end

function T = adaptive_runtime(root,repeats)
dataset = fullfile(root,'data','synthetic_v2','validation');
meta = readtable(fullfile(dataset,'metadata.csv'),TextType='string');
[~,selection] = unique(meta.Model,'stable');
p = adaptive_default_params();
data = struct([]);
for i = selection'
    id = sprintf('%06d',str2double(string(meta.ID(i))));
    X = load_image(fullfile(dataset,'corrupted',[id '.png']));
    A = adaptive_moire_filter(X,p);
    B = adaptive_moire_filter_optimized(X,p);
    err = max(abs(A(:)-B(:)));
    assert(err<1e-9,'Adaptive equivalence tolerance exceeded for %s.',id);
    for k = 1:repeats
        for method = ["legacy","optimized"]
            t = tic;
            if method=="legacy", adaptive_moire_filter(X,p); else, adaptive_moire_filter_optimized(X,p); end
            data = append(data,struct('ID',string(id),'Model',meta.Model(i),'Method',method, ...
                'Repeat',k,'Runtime_ms',1000*toc(t),'MaxPixelDifference',err));
        end
    end
end
T = struct2table(data);
end

function plot_fourier(T,field,units,path)
fig = figure('Visible','off');
ax = axes(fig); hold(ax,'on');
for method = unique(T.Method)'
    subset = T(T.Method==method,:);
    values = max(subset.(field),eps);
    plot(ax,subset.Rows,values,'-o','DisplayName',method);
end
ax.XScale = 'log'; ax.YScale = 'log';
xlabel(ax,'Transform side or signal length'); ylabel(ax,units);
legend(ax,'Location','best'); grid(ax,'on');
exportgraphics(fig,path); close(fig);
end
