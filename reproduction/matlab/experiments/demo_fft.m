
function demo_fft()

    x = [4 6 2 8];

    % All Fourier implementations
    X_dft = custom_dft(x);

    X_recursive = custom_fft(x);

    X_iterative = custom_fft_iterative(x);

    X_matlab = fft(x);

    % Inverse FFT
    reconstructed = custom_ifft(X_recursive);

    % Error measurements
    recursiveError = custom_max_error( ...
        X_recursive, X_matlab);

    iterativeError = custom_max_error( ...
        X_iterative, X_matlab);

    reconstructionError = custom_mse( ...
        x, reconstructed);

    fprintf('\n====================================\n');
    fprintf('         CUSTOM FFT ANALYSIS\n');
    fprintf('====================================\n');

    fprintf('\nInput signal:\n');
    disp(x);

    fprintf('Custom DFT:\n');
    disp(X_dft);

    fprintf('Recursive FFT:\n');
    disp(X_recursive);

    fprintf('Iterative FFT:\n');
    disp(X_iterative);

    fprintf('MATLAB FFT:\n');
    disp(X_matlab);

    fprintf('Reconstructed signal:\n');
    disp(reconstructed);

    fprintf('Recursive FFT error: %.12e\n', ...
        recursiveError);

    fprintf('Iterative FFT error: %.12e\n', ...
        iterativeError);

    fprintf('Reconstruction MSE: %.12e\n', ...
        reconstructionError);

    % Visualization
    N = length(x);
    k = 0:N-1;

    figure('Name', 'MoireLab - FFT Analysis', ...
        'Color', 'white');

    tiledlayout(2,3);

    nexttile;
    stem(k, x, 'filled');
    title('Input Signal');
    grid on;

    nexttile;
    stem(k, abs(X_dft), 'filled');
    title('Custom DFT');
    grid on;

    nexttile;
    stem(k, abs(X_recursive), 'filled');
    title('Recursive FFT');
    grid on;

    nexttile;
    stem(k, abs(X_iterative), 'filled');
    title('Iterative FFT');
    grid on;

    nexttile;
    stem(k, abs(X_matlab), 'filled');
    title('MATLAB FFT');
    grid on;

    nexttile;
    stem(k, real(reconstructed), 'filled');
    title('Reconstructed Signal');
    grid on;

    sgtitle('DFT and FFT Algorithm Comparison');

end
