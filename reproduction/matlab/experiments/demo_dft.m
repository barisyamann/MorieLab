
function demo_dft()

    close all;
    clc;

    % Input signal
    x = [4 6 2 8];

    N = length(x);

    % Custom Fourier Transform
    X = custom_dft(x);

    % Custom Inverse Fourier Transform
    reconstructed = custom_idft(X);

    % Spectrum analysis
    A = custom_magnitude(X);
    P = custom_phase(X);
    L = custom_log_magnitude(X);

    % Reference implementation
    X_reference = fft(x);

    % Error calculations
    dftError = custom_max_error(X, X_reference);

    reconstructionError = custom_mse(x, reconstructed);

    % Display results
    fprintf('====================================\n');
    fprintf('      CUSTOM FOURIER ANALYSIS\n');
    fprintf('====================================\n');

    fprintf('\nInput signal:\n');
    disp(x);

    fprintf('Custom DFT:\n');
    disp(X);

    fprintf('MATLAB FFT reference:\n');
    disp(X_reference);

    fprintf('Magnitude:\n');
    disp(A);

    fprintf('Phase (degrees):\n');
    disp(P*180/pi);

    fprintf('Log magnitude:\n');
    disp(L);

    fprintf('Reconstructed signal:\n');
    disp(reconstructed);

    fprintf('Maximum DFT error: %.12e\n', dftError);

    fprintf('Reconstruction MSE: %.12e\n', ...
        reconstructionError);

    % Visualize results
    figure('Name', 'MoireLab - Fourier Analysis', ...
           'Color', 'white');

    tiledlayout(2,3);

    nexttile;

    stem(0:N-1, x, 'filled');

    title('Input Signal');
    xlabel('Sample Index');
    ylabel('Amplitude');
    grid on;

    nexttile;

    stem(0:N-1, A, 'filled');

    title('Magnitude Spectrum');
    xlabel('Frequency Index');
    ylabel('Magnitude');
    grid on;

    nexttile;

    stem(0:N-1, P*180/pi, 'filled');

    title('Phase Spectrum');
    xlabel('Frequency Index');
    ylabel('Degrees');
    grid on;

    nexttile;

    stem(0:N-1, L, 'filled');

    title('Log Magnitude');
    xlabel('Frequency Index');
    grid on;

    nexttile;

    stem(0:N-1, real(reconstructed), 'filled');

    title('Reconstructed Signal');
    xlabel('Sample Index');
    grid on;

    nexttile;

    stem(0:N-1, abs(x-reconstructed), 'filled');

    title('Reconstruction Error');
    xlabel('Sample Index');
    grid on;

    sgtitle('Custom DFT and IDFT Analysis');

end
