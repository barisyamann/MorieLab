
function tests = test_moire_generation

    tests = functiontests(localfunctions);

end


function p = fixedParams()

    p.A = 0.2;
    p.u = 4;
    p.v = 3;
    p.phase = 0;
    p.chirpX = 0;
    p.chirpY = 0;

end


function testSingleFrequency(testCase)

    I = 0.5*ones(32,32);

    p = fixedParams();

    [G, pattern] = ...
        generate_moire(I, 'single', p);

    verifyEqual(testCase, ...
        G, I + pattern, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        G(1,1), 0.7, ...
        'AbsTol', 1e-10);

end


function testExpectedMSE(testCase)

    I = 0.5*ones(32,32);

    p = fixedParams();

    [~, ~, meta] = ...
        generate_moire(I, 'single', p);

    expectedMSE = p.A^2/2;

    verifyEqual(testCase, ...
        meta.MSE, expectedMSE, ...
        'AbsTol', 1e-10);

end


function testFourierPeaks(testCase)

    N = 32;

    I = 0.5*ones(N,N);

    p = fixedParams();

    G = generate_moire(I, 'single', p);

    F = custom_fftshift2(custom_fft2(G));

    center = N/2 + 1;

    expectedDC = 0.5*N*N;

    expectedPeak = p.A*N*N/2;

    verifyEqual(testCase, ...
        abs(F(center,center)), ...
        expectedDC, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        abs(F(center+p.v,center+p.u)), ...
        expectedPeak, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        abs(F(center-p.v,center-p.u)), ...
        expectedPeak, ...
        'AbsTol', 1e-10);

end


function testMultiFrequency(testCase)

    I = 0.5*ones(32,32);

    p.A = [0.1 0.05];
    p.u = [4 7];
    p.v = [3 -2];
    p.phase = [0 0];

    [G, pattern] = ...
        generate_moire(I, 'multi', p);

    verifyEqual(testCase, ...
        pattern(1,1), 0.15, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        G(1,1), 0.65, ...
        'AbsTol', 1e-10);

end


function testMultiFrequencyPeaks(testCase)

    N = 32;

    I = 0.5*ones(N,N);

    p.A = [0.1 0.05];
    p.u = [4 7];
    p.v = [3 -2];
    p.phase = [0 0];

    G = generate_moire(I, 'multi', p);

    F = custom_fftshift2(custom_fft2(G));

    center = N/2 + 1;

    for k = 1:numel(p.A)

        expected = p.A(k)*N*N/2;

        verifyEqual(testCase, ...
            abs(F(center+p.v(k), ...
                  center+p.u(k))), ...
            expected, ...
            'AbsTol', 1e-10);

        verifyEqual(testCase, ...
            abs(F(center-p.v(k), ...
                  center-p.u(k))), ...
            expected, ...
            'AbsTol', 1e-10);

    end

end


function testSpatialVariation(testCase)

    I = 0.5*ones(128,128);

    p = fixedParams();

    p.chirpX = 5;
    p.chirpY = 3;

    [G, pattern] = ...
        generate_moire(I, 'spatial', p);

    verifySize(testCase, G, [128 128]);

    verifyGreaterThan(testCase, ...
        std(pattern(:)), 0);

    verifyLessThanOrEqual(testCase, ...
        max(abs(pattern(:))), ...
        p.A + 1e-10);

end


function testColorMoire(testCase)

    I = 0.5*ones(32,32,3);

    p.A = [0.1 0.15 0.2];
    p.u = [3 5 7];
    p.v = [2 4 6];
    p.phase = [0 0 0];

    [G, pattern] = ...
        generate_moire(I, 'color', p);

    verifySize(testCase, G, [32 32 3]);

    verifyEqual(testCase, ...
        G(1,1,1), 0.6, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        G(1,1,2), 0.65, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        G(1,1,3), 0.7, ...
        'AbsTol', 1e-10);

    verifyFalse(testCase, ...
        isequal(pattern(:,:,1), ...
                pattern(:,:,2)));

end


function testMultiplicative(testCase)

    I = 0.5*ones(32,32);

    p = fixedParams();

    [G, pattern] = ...
        generate_moire( ...
        I, 'multiplicative', p);

    expected = I .* (1 + pattern);

    verifyEqual(testCase, ...
        G, expected, ...
        'AbsTol', 1e-10);

    verifyEqual(testCase, ...
        G(1,1), 0.6, ...
        'AbsTol', 1e-10);

end


function testClipping(testCase)

    I = 0.95*ones(32,32);

    p = fixedParams();

    [G, ~, meta] = ...
        generate_moire(I, 'single', p);

    verifyGreaterThanOrEqual(testCase, ...
        min(G(:)), 0);

    verifyLessThanOrEqual(testCase, ...
        max(G(:)), 1);

    verifyGreaterThan(testCase, ...
        meta.ClippingRatio, 0);

end


function testZeroAmplitude(testCase)

    I = rand(32,32,3);

    p = fixedParams();

    p.A = 0;

    [G, ~, meta] = ...
        generate_moire(I, 'single', p);

    verifyEqual(testCase, G, I);

    verifyEqual(testCase, meta.MSE, 0);

end


function testReproducibility(testCase)

    oldRng = rng;
    cleanup = onCleanup(@() rng(oldRng));

    I = 0.5*ones(128,128,3);

    rng(42);

    G1 = generate_moire(I, 'multi');

    rng(42);

    G2 = generate_moire(I, 'multi');

    verifyEqual(testCase, G1, G2);

end


function testAllModels(testCase)

    rng(42);

    I = rand(128,128,3);

    modes = {
        'single'
        'multi'
        'spatial'
        'color'
        'multiplicative'
    };

    for k = 1:numel(modes)

        [G, pattern, meta] = ...
            generate_moire(I, modes{k});

        verifySize(testCase, G, size(I));

        verifySize(testCase, ...
            pattern, size(I));

        verifyTrue(testCase, ...
            all(isfinite(G(:))));

        verifyGreaterThanOrEqual(testCase, ...
            min(G(:)), 0);

        verifyLessThanOrEqual(testCase, ...
            max(G(:)), 1);

        verifyGreaterThanOrEqual(testCase, ...
            meta.MSE, 0);

    end

end
