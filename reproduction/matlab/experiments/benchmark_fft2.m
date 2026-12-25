
function results = benchmark_fft2()
    % BENCHMARK_FFT2
    % Compares custom recursive FFT2,
    % iterative FFT2 and MATLAB FFT2.

    rng(42);

    sizes = [16 32 64 128 256];

    count = numel(sizes);

    recursiveTimes = zeros(count, 1);
    iterativeTimes = zeros(count, 1);
    matlabTimes = zeros(count, 1);

    recursiveErrors = zeros(count, 1);
    iterativeErrors = zeros(count, 1);

    reconstructionErrors = zeros(count, 1);

    fprintf('\n====================================\n');
    fprintf('         2D FFT BENCHMARK\n');
    fprintf('====================================\n\n');

    for i = 1:count

        N = sizes(i);

        I = rand(N, N);

        fprintf('Testing %d x %d image...\n', N, N);

        % Execution time
        recursiveTimes(i) = timeit( ...
            @() custom_fft2(I, 'recursive'));

        iterativeTimes(i) = timeit( ...
            @() custom_fft2(I, 'iterative'));

        matlabTimes(i) = timeit( ...
            @() fft2(I));

        % Fourier accuracy
        reference = fft2(I);

        F_recursive = custom_fft2( ...
            I, 'recursive');

        F_iterative = custom_fft2( ...
            I, 'iterative');

        recursiveErrors(i) = custom_max_error( ...
            F_recursive, reference);

        iterativeErrors(i) = custom_max_error( ...
            F_iterative, reference);

        % Reconstruction accuracy
        R = custom_ifft2(F_iterative);

        reconstructionErrors(i) = ...
            custom_mse(I, R);

    end

    results = table( ...
        sizes(:), ...
        sizes(:).^2, ...
        recursiveTimes, ...
        iterativeTimes, ...
        matlabTimes, ...
        recursiveErrors, ...
        iterativeErrors, ...
        reconstructionErrors, ...
        'VariableNames', { ...
        'Image_Size', ...
        'Pixel_Count', ...
        'Recursive_Time', ...
        'Iterative_Time', ...
        'MATLAB_Time', ...
        'Recursive_Error', ...
        'Iterative_Error', ...
        'Reconstruction_MSE'});

    disp(results);

    % Create performance graphs
    fig = figure( ...
        'Name', '2D FFT Benchmark', ...
        'Color', 'white');

    tiledlayout(1,2);

    nexttile;

    loglog(sizes, recursiveTimes, ...
        '-o', 'LineWidth', 1.5);

    hold on;

    loglog(sizes, iterativeTimes, ...
        '-s', 'LineWidth', 1.5);

    loglog(sizes, matlabTimes, ...
        '-d', 'LineWidth', 1.5);

    xlabel('Image Side Length');
    ylabel('Execution Time (seconds)');
    title('2D FFT Execution Time');

    legend('Recursive FFT2', ...
        'Iterative FFT2', ...
        'MATLAB FFT2', ...
        'Location', 'northwest');

    grid on;

    nexttile;

    semilogy(sizes, max(recursiveErrors, eps), ...
        '-o', 'LineWidth', 1.5);

    hold on;

    semilogy(sizes, max(iterativeErrors, eps), ...
        '-s', 'LineWidth', 1.5);

    xlabel('Image Side Length');
    ylabel('Maximum Absolute Error');
    title('Numerical Accuracy');

    legend('Recursive FFT2', ...
        'Iterative FFT2', ...
        'Location', 'best');

    grid on;

    % Export results
    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    resultDir = fullfile( ...
        projectRoot, 'outputs', 'results');
    resultDir = create_experiment_directory(resultDir,mfilename);

    figureDir = fullfile( ...
        projectRoot, 'outputs', 'figures');
    figureDir = create_experiment_directory(figureDir,mfilename);

    if ~exist(resultDir, 'dir')
        mkdir(resultDir);
    end

    if ~exist(figureDir, 'dir')
        mkdir(figureDir);
    end

    writetable(results, ...
        fullfile(resultDir, 'fft2_benchmark.csv'));

    exportgraphics(fig, ...
        fullfile(figureDir, 'fft2_benchmark.png'), ...
        'Resolution', 200);

end
