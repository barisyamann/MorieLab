
function tests = test_custom_fft2

    tests = functiontests(localfunctions);

end


function testKnownMatrix(testCase)

    I = [
        15 13 11 13;
        12 10  8 10;
         9  7  5  7;
        12 10  8 10
    ];

    expected = [
        160 16 0 16;
         24  0 0  0;
          0  0 0  0;
         24  0 0  0
    ];

    verifyEqual(testCase, ...
        custom_fft2(I), expected, ...
        'AbsTol', 1e-10);

end


function testRecursiveFFT2(testCase)

    rng(42);

    I = rand(16, 16);

    verifyEqual(testCase, ...
        custom_fft2(I, 'recursive'), ...
        fft2(I), ...
        'AbsTol', 1e-10);

end


function testIterativeFFT2(testCase)

    rng(42);

    I = rand(16, 16);

    verifyEqual(testCase, ...
        custom_fft2(I, 'iterative'), ...
        fft2(I), ...
        'AbsTol', 1e-10);

end


function testRectangularMatrix(testCase)

    rng(42);

    I = rand(8, 32);

    verifyEqual(testCase, ...
        custom_fft2(I), fft2(I), ...
        'AbsTol', 1e-10);

end


function testComplexMatrix(testCase)

    rng(42);

    I = rand(8, 8) + 1i*rand(8, 8);

    verifyEqual(testCase, ...
        custom_fft2(I), fft2(I), ...
        'AbsTol', 1e-10);

end


function testReconstruction(testCase)

    rng(42);

    I = rand(16, 32);

    R = custom_ifft2(custom_fft2(I));

    verifyEqual(testCase, ...
        R, I, 'AbsTol', 1e-10);

end


function testInverseAgainstMATLAB(testCase)

    rng(42);

    F = randn(8, 16) + 1i*randn(8, 16);

    verifyEqual(testCase, ...
        custom_ifft2(F), ifft2(F), ...
        'AbsTol', 1e-10);

end


function testConstantImage(testCase)

    I = 5*ones(8, 8);

    expected = zeros(8, 8);

    expected(1, 1) = 5*64;

    verifyEqual(testCase, ...
        custom_fft2(I), expected, ...
        'AbsTol', 1e-10);

end


function testImpulseImage(testCase)

    I = zeros(8, 8);

    I(1, 1) = 1;

    expected = ones(8, 8);

    verifyEqual(testCase, ...
        custom_fft2(I), expected, ...
        'AbsTol', 1e-10);

end


function testDCComponent(testCase)

    rng(42);

    I = rand(8, 16);

    F = custom_fft2(I);

    verifyEqual(testCase, ...
        F(1,1), sum(I(:)), ...
        'AbsTol', 1e-10);

end


function testConjugateSymmetry(testCase)

    rng(42);

    I = rand(8, 16);

    F = custom_fft2(I);

    [M, N] = size(F);

    for v = 0:M-1
        for u = 0:N-1

            symmetricRow = mod(-v, M) + 1;
            symmetricCol = mod(-u, N) + 1;

            verifyEqual(testCase, ...
                F(symmetricRow, symmetricCol), ...
                conj(F(v+1, u+1)), ...
                'AbsTol', 1e-10);

        end
    end

end


function testParseval2D(testCase)

    rng(42);

    I = rand(8, 16);

    F = custom_fft2(I);

    spatialEnergy = sum(abs(I(:)).^2);

    frequencyEnergy = ...
        sum(abs(F(:)).^2)/numel(I);

    verifyEqual(testCase, ...
        spatialEnergy, frequencyEnergy, ...
        'AbsTol', 1e-10);

end


function testPadding(testCase)

    I = ones(5, 7);

    [P, originalSize] = pad_to_power2(I);

    verifyEqual(testCase, size(P), [8 8]);

    verifyEqual(testCase, originalSize, [5 7]);

    verifyEqual(testCase, P(1:5,1:7), I);

    verifyEqual(testCase, nnz(P), 35);

end


function testPaddingReconstruction(testCase)

    rng(42);

    I = rand(5, 7);

    [F, originalSize] = custom_image_fft(I);

    R = custom_image_ifft(F, originalSize);

    verifyEqual(testCase, ...
        R, I, 'AbsTol', 1e-10);

end


function testRGBImage(testCase)

    rng(42);

    I = rand(8, 16, 3);

    [F, originalSize] = custom_image_fft(I);

    for c = 1:3

        verifyEqual(testCase, ...
            F(:,:,c), fft2(I(:,:,c)), ...
            'AbsTol', 1e-10);

    end

    R = custom_image_ifft(F, originalSize);

    verifyEqual(testCase, ...
        R, I, 'AbsTol', 1e-10);

end


function testRGBPadding(testCase)

    rng(42);

    I = rand(5, 7, 3);

    [F, originalSize] = custom_image_fft(I);

    verifyEqual(testCase, ...
        size(F), [8 8 3]);

    R = custom_image_ifft(F, originalSize);

    verifyEqual(testCase, ...
        R, I, 'AbsTol', 1e-10);

end


function testFFTShiftEven(testCase)

    F = reshape(1:16, 4, 4);

    verifyEqual(testCase, ...
        custom_fftshift2(F), fftshift(F));

end


function testFFTShiftOdd(testCase)

    F = reshape(1:35, 5, 7);

    verifyEqual(testCase, ...
        custom_fftshift2(F), fftshift(F));

end


function testInverseShift(testCase)

    for M = [4 5]
        for N = [6 7]

            F = reshape(1:M*N, M, N);

            shifted = custom_fftshift2(F);

            R = custom_ifftshift2(shifted);

            verifyEqual(testCase, R, F);

            verifyEqual(testCase, ...
                custom_ifftshift2(F), ...
                ifftshift(F));

        end
    end

end


function testRGBShift(testCase)

    F = reshape(1:60, 4, 5, 3);

    expected = fftshift(fftshift(F, 1), 2);

    verifyEqual(testCase, ...
        custom_fftshift2(F), expected);

    verifyEqual(testCase, ...
        custom_ifftshift2(expected), F);

end


function testInvalidSize(testCase)

    I = rand(5, 7);

    verifyError(testCase, ...
        @() custom_fft2(I), ...
        'custom_fft2:InvalidSize');

end
