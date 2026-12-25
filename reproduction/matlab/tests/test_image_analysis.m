
function tests = test_image_analysis

    tests = functiontests(localfunctions);

end


function testGrayscaleConversion(testCase)

    I = zeros(2, 2, 3);

    I(:,:,1) = 1;

    result = custom_rgb2gray(I);

    expected = 0.299*ones(2, 2);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end


function testFrequencyGridEven(testCase)

    [U, V, FX, FY, D] = ...
        custom_frequency_grid(4, 4);

    verifyEqual(testCase, ...
        U(1,:), [-2 -1 0 1]);

    verifyEqual(testCase, ...
        V(:,1), [-2; -1; 0; 1]);

    verifyEqual(testCase, FX(3,3), 0);

    verifyEqual(testCase, FY(3,3), 0);

    verifyEqual(testCase, D(3,3), 0);

end


function testFrequencyGridOdd(testCase)

    [U, V] = custom_frequency_grid(5, 7);

    verifyEqual(testCase, ...
        U(1,:), [-3 -2 -1 0 1 2 3]);

    verifyEqual(testCase, ...
        V(:,1), [-2; -1; 0; 1; 2]);

end


function testFrequencyInspection(testCase)

    Fs = complex(zeros(256, 256));

    Fs(141,145) = 122880 + 163840i;

    info = inspect_frequency(Fs, 141, 145);

    verifyEqual(testCase, info.U, 16);

    verifyEqual(testCase, info.V, 12);

    verifyEqual(testCase, ...
        info.PeriodPixels, 12.8, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        info.Amplitude, 6.25, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        info.SymmetricRow, 117);

    verifyEqual(testCase, ...
        info.SymmetricColumn, 113);

end


function testDCInspection(testCase)

    Fs = zeros(8, 8);

    Fs(5,5) = 32;

    info = inspect_frequency(Fs, 5, 5);

    verifyEqual(testCase, info.Amplitude, 0.5);

    verifyEqual(testCase, info.PeriodPixels, Inf);

    verifyTrue(testCase, isnan(info.StripeAngle));

end


function testSinusoidalImage(testCase)

    N = 32;

    [X, Y] = meshgrid(0:N-1, 0:N-1);

    I = 0.5 + 0.2*cos( ...
        2*pi*(4*X/N + 3*Y/N));

    F = custom_fft2(I);

    Fs = custom_fftshift2(F);

    info = inspect_frequency(Fs, 20, 21);

    verifyEqual(testCase, ...
        info.Amplitude, 0.2, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        info.PeriodPixels, 6.4, ...
        'AbsTol', 1e-10);

end


function testAnalysisReconstruction(testCase)

    rng(42);

    I = rand(13, 17, 3);

    result = analyze_image(I);

    verifyEqual(testCase, ...
        result.Reconstructed, I, ...
        'AbsTol', 1e-10);

    verifyLessThan(testCase, ...
        result.MSE, 1e-20);

    verifyEqual(testCase, ...
        result.PaddedSize, [16 32 3]);

end


function testImageNormalization(testCase)

    raw = uint8([0 64; 128 255]);

    filePath = [tempname, '.png'];

    imwrite(raw, filePath);

    cleanup = onCleanup(@() delete(filePath));

    I = load_image(filePath);

    expected = double(raw)/255;

    verifyEqual(testCase, I, expected, ...
        'AbsTol', 1e-10);

end
