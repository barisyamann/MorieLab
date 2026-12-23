
function tests = test_custom_dft

    tests = functiontests(localfunctions);

end


function testKnownSignal(testCase)

    x = [4 6 2 8];

    expected = [20 2+2i -8 2-2i];

    result = custom_dft(x);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end


function testConstantSignal(testCase)

    x = [5 5 5 5];

    expected = [20 0 0 0];

    result = custom_dft(x);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end


function testImpulseSignal(testCase)

    x = [1 0 0 0];

    expected = [1 1 1 1];

    result = custom_dft(x);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end


function testComplexSignal(testCase)

    x = [1+2i 3-1i 4 2i];

    result = custom_dft(x);

    expected = fft(x);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end


function testOddLength(testCase)

    x = [1 2 3 4 5];

    result = custom_dft(x);

    expected = fft(x);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end


function testRandomSignal(testCase)

    rng(42);

    x = rand(1, 32);

    result = custom_dft(x);

    expected = fft(x);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end


function testReconstruction(testCase)

    x = [4 6 2 8 12 18 20 30];

    X = custom_dft(x);

    reconstructed = custom_idft(X);

    verifyEqual(testCase, reconstructed, x, ...
        'AbsTol', 1e-10);

end


function testComplexReconstruction(testCase)

    x = [1+2i 3-4i 5 6i];

    reconstructed = custom_idft(custom_dft(x));

    verifyEqual(testCase, reconstructed, x, ...
        'AbsTol', 1e-10);

end


function testDCComponent(testCase)

    x = [4 6 2 8];

    X = custom_dft(x);

    verifyEqual(testCase, X(1), sum(x), ...
        'AbsTol', 1e-10);

end


function testConjugateSymmetry(testCase)

    x = [4 6 2 8];

    X = custom_dft(x);

    N = length(X);

    for k = 0:N-1

        symmetricIndex = mod(-k, N);

        verifyEqual(testCase, ...
            X(symmetricIndex+1), ...
            conj(X(k+1)), ...
            'AbsTol', 1e-10);

    end

end


function testColumnVector(testCase)

    x = [4; 6; 2; 8];

    result = custom_dft(x);

    expected = fft(x);

    verifyEqual(testCase, result, expected, ...
        'AbsTol', 1e-10);

end
