
function tests = test_adaptive_filtering

    tests = functiontests(localfunctions);

end


function [I,G] = controlledImage()

    I = 0.5*ones(64,64);

    p.A = 0.2;
    p.u = 8;
    p.v = 6;
    p.phase = 0;

    G = generate_moire(I,'single',p);

end


function testBackgroundConstant(testCase)

    L = 3*ones(16,16);

    B = estimate_spectral_background(L,7);

    verifyEqual(testCase,B,L);

end


function testBackgroundImpulse(testCase)

    L = 2*ones(16,16);

    L(8,8) = 12;

    B = estimate_spectral_background(L,3);

    verifyEqual(testCase,B(8,8),2);

    verifyEqual(testCase,L(8,8)-B(8,8),10);

end


function testAutomaticPeakDetection(testCase)

    [~,G] = controlledImage();

    Fs = custom_fftshift2(custom_fft2(G));

    params = adaptive_default_params();

    [peaks,~] = detect_moire_peaks(Fs,params);

    verifyEqual(testCase,numel(peaks),1);

    verifyEqual(testCase, ...
        abs(peaks(1).FrequencyX),8/64, ...
        'AbsTol',1e-12);

    verifyEqual(testCase, ...
        abs(peaks(1).FrequencyY),6/64, ...
        'AbsTol',1e-12);

    verifyGreaterThan(testCase, ...
        peaks(1).FrequencyX* ...
        peaks(1).FrequencyY,0);

end


function testConstantImageNoPeaks(testCase)

    I = 0.5*ones(64,64);

    Fs = custom_fftshift2(custom_fft2(I));

    params = adaptive_default_params();

    [peaks,~] = detect_moire_peaks(Fs,params);

    verifyEmpty(testCase,peaks);

end


function testEmptyMaskIdentity(testCase)

    params = adaptive_default_params();

    H = create_adaptive_notch_mask( ...
        32,32,[],params);

    verifyEqual(testCase,H,ones(32));

end


function testAdaptiveStrength(testCase)

    params = adaptive_default_params();

    params.family = 'gaussian';

    p.FrequencyX = 8/64;
    p.FrequencyY = 6/64;

    p.Width = 1/64;
    p.Strength = 0.75;

    H = create_adaptive_notch_mask( ...
        64,64,p,params);

    centerRow = 33+6;
    centerCol = 33+8;

    verifyEqual(testCase, ...
        H(centerRow,centerCol),0.25, ...
        'AbsTol',1e-10);

end


function testAdaptiveMaskSymmetry(testCase)

    params = adaptive_default_params();

    p.FrequencyX = 8/64;
    p.FrequencyY = 6/64;

    p.Width = 2/64;
    p.Strength = 0.9;

    families = {'gaussian','butterworth'};

    for k = 1:numel(families)

        params.family = families{k};

        H = create_adaptive_notch_mask( ...
            64,64,p,params);

        U = custom_ifftshift2(H);

        rows = mod(-(0:63),64)+1;
        cols = mod(-(0:63),64)+1;

        verifyEqual(testCase, ...
            U,U(rows,cols), ...
            'AbsTol',1e-10);

        verifyEqual(testCase,H(33,33),1);

        verifyGreaterThanOrEqual( ...
            testCase,min(H(:)),0);

        verifyLessThanOrEqual( ...
            testCase,max(H(:)),1);

    end

end


function testAutomaticRestoration(testCase)

    [I,G] = controlledImage();

    params = adaptive_default_params();

    families = {'gaussian','butterworth'};

    for k = 1:numel(families)

        params.family = families{k};

        R = adaptive_moire_filter(G,params);

        before = custom_mse(I,G);
        after = custom_mse(I,R);

        verifyLessThan(testCase, ...
            after,before/100);

    end

end


function testCleanConstantPreservation(testCase)

    I = 0.5*ones(32,32,3);

    [R,details] = adaptive_moire_filter(I);

    verifyEqual(testCase, ...
        R,I,'AbsTol',1e-10);

    verifyEqual(testCase, ...
        sum(details.PeakCount),0);

end


function testRGBAdaptiveRestoration(testCase)

    I = 0.5*ones(64,64,3);

    p.A = [0.1 0.15 0.2];

    p.u = [8 10 12];
    p.v = [6 4 8];

    p.phase = [0 0 0];

    G = generate_moire(I,'color',p);

    [R,details] = adaptive_moire_filter(G);

    verifySize(testCase,R,size(I));

    verifyEqual(testCase, ...
        details.PeakCount,[1;1;1]);

    verifyLessThan(testCase, ...
        custom_mse(I,R), ...
        custom_mse(I,G)/100);

end
