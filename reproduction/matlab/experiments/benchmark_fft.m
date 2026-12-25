
function results = benchmark_fft()

    rng(42);

    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    sizes = [8 16 32 64 128 256 512 1024];

    count = numel(sizes);

    dftTimes = zeros(count, 1);
    recursiveTimes = zeros(count, 1);
    iterativeTimes = zeros(count, 1);
    matlabTimes = zeros(count, 1);

    recursiveErrors = zeros(count, 1);
    iterativeErrors = zeros(count, 1);

    fprintf('\n====================================\n');
    fprintf('          FFT BENCHMARK\n');
    fprintf('====================================\n\n');

    for i = 1:count

        N = sizes(i);

        x = randn(1, N);

        fprintf('Testing N = %d...\n', N);

        % Reliable execution time measurements
        dftTimes(i) = timeit( ...
            @() custom_dft(x));

        recursiveTimes(i) = timeit( ...
            @() custom_fft(x));

        iterativeTimes(i) = timeit( ...
            @() custom_fft_iterative(x));

        matlabTimes(i) = timeit( ...
            @() fft(x));

        % Numerical accuracy
        reference = fft(x);

        recursiveErrors(i) = custom_max_error( ...
            custom_fft(x), reference);

        iterativeErrors(i) = custom_max_error( ...
            custom_fft_iterative(x), reference);

    end

    recursiveSpeedup = dftTimes ./ recursiveTimes;
    iterativeSpeedup = dftTimes ./ iterativeTimes;

    results = table( ...
        sizes(:), ...
        dftTimes, ...
        recursiveTimes, ...
        iterativeTimes, ...
        matlabTimes, ...
        recursiveSpeedup, ...
        iterativeSpeedup, ...
        recursiveErrors, ...
        iterativeErrors, ...
        'VariableNames', { ...
        'N', ...
        'DFT_Time', ...
        'RecursiveFFT_Time', ...
        'IterativeFFT_Time', ...
        'MATLABFFT_Time', ...
        'Recursive_Speedup', ...
        'Iterative_Speedup', ...
        'Recursive_Error', ...
        'Iterative_Error'});

    disp(results);

    resultDir = fullfile(projectRoot, ...
        'outputs', 'results');
    resultDir = create_experiment_directory(resultDir,mfilename);


    figureDir = fullfile(projectRoot, ...
        'outputs', 'figures');
    figureDir = create_experiment_directory(figureDir,mfilename);


    if ~exist(resultDir, 'dir')
        mkdir(resultDir);
    end

    if ~exist(figureDir, 'dir')
        mkdir(figureDir);
    end

    writetable(results, ...
        fullfile(resultDir, 'fft_benchmark.csv'));

    fig = figure( ...
        'Name', 'FFT Performance Benchmark', ...
        'Color', 'white');

    tiledlayout(1,2);

    nexttile;

    loglog(sizes, dftTimes, '-o', ...
        'LineWidth', 1.5);

    hold on;

    loglog(sizes, recursiveTimes, '-s', ...
        'LineWidth', 1.5);

    loglog(sizes, iterativeTimes, '-^', ...
        'LineWidth', 1.5);

    loglog(sizes, matlabTimes, '-d', ...
        'LineWidth', 1.5);

    xlabel('Signal Length (N)');
    ylabel('Execution Time (seconds)');
    title('Execution Time Comparison');

    legend('Custom DFT', ...
        'Recursive FFT', ...
        'Iterative FFT', ...
        'MATLAB FFT', ...
        'Location', 'northwest');

    grid on;

    nexttile;

    semilogx(sizes, recursiveSpeedup, '-o', ...
        'LineWidth', 1.5);

    hold on;

    semilogx(sizes, iterativeSpeedup, '-s', ...
        'LineWidth', 1.5);

    yline(1, '--');

    xlabel('Signal Length (N)');
    ylabel('Speedup over DFT');
    title('FFT Speedup');

    legend('Recursive FFT', ...
        'Iterative FFT', ...
        'Location', 'northwest');

    grid on;

    exportgraphics(fig, ...
        fullfile(figureDir, 'fft_benchmark.png'), ...
        'Resolution', 200);

end
