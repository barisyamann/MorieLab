
function demo_fft2()
    % DEMO_FFT2
    % Numerical and visual verification of custom FFT2.

    I = [
        15 13 11 13;
        12 10  8 10;
         9  7  5  7;
        12 10  8 10
    ];

    % Custom FFT implementations
    F_recursive = custom_fft2(I, 'recursive');

    F_iterative = custom_fft2(I, 'iterative');

    % MATLAB reference
    F_reference = fft2(I);

    % Shifted spectrum
    F_shifted = custom_fftshift2(F_iterative);

    % Spectral analysis
    magnitudeSpectrum = custom_magnitude(F_shifted);

    logSpectrum = custom_log_magnitude(F_shifted);

    phaseSpectrum = custom_phase(F_shifted);

    % Inverse shift
    F_unshifted = custom_ifftshift2(F_shifted);

    % Reconstruction
    R = custom_ifft2(F_unshifted);

    % Numerical errors
    recursiveError = custom_max_error( ...
        F_recursive, F_reference);

    iterativeError = custom_max_error( ...
        F_iterative, F_reference);

    mseValue = custom_mse(I, R);

    errorMap = abs(I - R);

    imaginaryError = max(abs(imag(R(:))));

    % Print results
    fprintf('\n====================================\n');
    fprintf('       CUSTOM 2D FFT ANALYSIS\n');
    fprintf('====================================\n');

    fprintf('\nInput image:\n');
    disp(I);

    fprintf('Recursive 2D FFT:\n');
    disp(F_recursive);

    fprintf('Iterative 2D FFT:\n');
    disp(F_iterative);

    fprintf('MATLAB FFT2 reference:\n');
    disp(F_reference);

    fprintf('Shifted spectrum:\n');
    disp(F_shifted);

    fprintf('Reconstructed image:\n');
    disp(real(R));

    fprintf('Recursive FFT2 Error: %.12e\n', ...
        recursiveError);

    fprintf('Iterative FFT2 Error: %.12e\n', ...
        iterativeError);

    fprintf('Reconstruction MSE: %.12e\n', ...
        mseValue);

    fprintf('Maximum imaginary residual: %.12e\n', ...
        imaginaryError);

    fprintf('Original mean: %.6f\n', mean(I(:)));

    fprintf('DC-based mean: %.6f\n', ...
        real(F_iterative(1,1))/numel(I));

    % Visual comparison
    fig = figure( ...
        'Name', 'MoireLab - Custom 2D FFT', ...
        'Color', 'white');

    tiledlayout(2,3);

    ax = nexttile;
    imagesc(I, [min(I(:)), max(I(:))]);
    axis image;
    colorbar;
    colormap(ax, gray(256));
    title('Input Image');

    ax = nexttile;
    imagesc(magnitudeSpectrum);
    axis image;
    colorbar;
    colormap(ax, gray(256));
    title('Magnitude Spectrum');

    ax = nexttile;
    imagesc(logSpectrum);
    axis image;
    colorbar;
    colormap(ax, gray(256));
    title('Log Magnitude Spectrum');

    ax = nexttile;
    h = imagesc(phaseSpectrum, [-pi pi]);
    set(h, 'AlphaData', ~isnan(phaseSpectrum));
    axis image;
    colorbar;
    colormap(ax, hsv(256));
    title('Phase Spectrum');

    ax = nexttile;
    imagesc(real(R), [min(I(:)), max(I(:))]);
    axis image;
    colorbar;
    colormap(ax, gray(256));
    title('Reconstructed Image');

    ax = nexttile;
    imagesc(errorMap);
    axis image;
    colorbar;
    colormap(ax, parula(256));
    title('Reconstruction Error');

    sgtitle('Custom 2D Fourier Transform');

    % Export figure
    projectRoot = fileparts(fileparts( ...
        fileparts(mfilename('fullpath'))));

    outputDir = fullfile( ...
        projectRoot, 'outputs', 'figures');
    outputDir = create_experiment_directory(outputDir,mfilename);

    if ~exist(outputDir, 'dir')
        mkdir(outputDir);
    end

    exportgraphics(fig, ...
        fullfile(outputDir, 'custom_fft2_demo.png'), ...
        'Resolution', 200);

end
