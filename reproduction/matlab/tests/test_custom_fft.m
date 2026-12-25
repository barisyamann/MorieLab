
function tests = test_custom_fft

    tests = functiontests(localfunctions);

end


function testKnownSignal(testCase)

    x = [4 6 2 8];

    expected = [20 2+2i -8 2-2i];

    verifyEqual(testCase, ...
        custom_fft(x), expected, ...
        'AbsTol', 1e-10);

end


function testRecursiveFFT(testCase)

    rng(42);

    for N = [1 2 4 8 16 32 64 128 256]

        x = randn(1, N);

        verifyEqual(testCase, ...
            custom_fft(x), fft(x), ...
            'AbsTol', 1e-10);

    end

end


function testIterativeFFT(testCase)

    rng(42);

    for N = [1 2 4 8 16 32 64 128 256]

        x = randn(1, N);

        verifyEqual(testCase, ...
            custom_fft_iterative(x), fft(x), ...
            'AbsTol', 1e-10);

    end

end


function testComplexInput(testCase)

    x = [1+2i 3-4i 5+6i 7-8i];

    expected = fft(x);

    verifyEqual(testCase, ...
        custom_fft(x), expected, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        custom_fft_iterative(x), expected, ...
        'AbsTol', 1e-10);

end


function testIFFTReconstruction(testCase)

    rng(42);

    x = randn(1, 128);

    reconstructed = custom_ifft(custom_fft(x));

    verifyEqual(testCase, ...
        reconstructed, x, ...
        'AbsTol', 1e-10);

end


function testIFFTAgainstMATLAB(testCase)

    X = [1+2i 3-4i 5+6i 7-8i];

    verifyEqual(testCase, ...
        custom_ifft(X), ifft(X), ...
        'AbsTol', 1e-10);

end


function testBitReverse(testCase)

    expected = [0 4 2 6 1 5 3 7];

    verifyEqual(testCase, ...
        custom_bit_reverse(8), expected);

end


function testColumnVector(testCase)

    x = [4; 6; 2; 8];

    verifyEqual(testCase, ...
        custom_fft(x), fft(x), ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        custom_fft_iterative(x), fft(x), ...
        'AbsTol', 1e-10);

end


function testInvalidLength(testCase)

    verifyError(testCase, ...
        @() custom_fft([1 2 3]), ...
        'custom_fft:InvalidLength');

    verifyError(testCase, ...
        @() custom_fft_iterative([1 2 3]), ...
        'custom_fft_iterative:InvalidLength');

end


function testParsevalTheorem(testCase)

    x = [4 6 2 8];

    X = custom_fft(x);

    spatialEnergy = sum(abs(x).^2);

    frequencyEnergy = sum(abs(X).^2)/length(x);

    verifyEqual(testCase, ...
        spatialEnergy, frequencyEnergy, ...
        'AbsTol', 1e-10);

end
