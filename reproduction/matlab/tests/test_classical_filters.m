
function tests = test_classical_filters
    tests = functiontests(localfunctions);
end


function p = defaultParams()

    p.cutoff = 0.1;
    p.lowCutoff = 0.05;
    p.highCutoff = 0.2;

    p.centers = [4/32 3/32];
    p.radius = 1/32;

    p.order = 2;
    p.preserveDC = true;

end


function testIdealLowpass(testCase)

    D = [0 0.05 0.1 0.2];

    H = lowpass_response(D,0.1,'ideal',2);

    verifyEqual(testCase,H,[1 1 1 0]);

end


function testGaussianLowpass(testCase)

    H = lowpass_response( ...
        [0 0.1 0.2],0.1,'gaussian',2);

    verifyEqual(testCase,H, ...
        [1 exp(-0.5) exp(-2)], ...
        'AbsTol',1e-12);

end


function testButterworthLowpass(testCase)

    H = lowpass_response( ...
        [0 0.1 0.2],0.1,'butterworth',2);

    verifyEqual(testCase,H, ...
        [1 0.5 1/17], ...
        'AbsTol',1e-12);

end


function testHighpassComplement(testCase)

    p = defaultParams();

    LP = create_frequency_filter( ...
        32,32,'lowpass','gaussian',p);

    HP = create_frequency_filter( ...
        32,32,'highpass','gaussian',p);

    verifyEqual(testCase,LP+HP, ...
        ones(32),'AbsTol',1e-12);

end


function testBandComplement(testCase)

    p = defaultParams();

    BP = create_frequency_filter( ...
        32,32,'bandpass','butterworth',p);

    BS = create_frequency_filter( ...
        32,32,'bandstop','butterworth',p);

    verifyEqual(testCase,BP+BS, ...
        ones(32),'AbsTol',1e-12);

end


function testAllFilterRanges(testCase)

    p = defaultParams();

    families = {'ideal','gaussian','butterworth'};

    types = {'lowpass','highpass', ...
        'bandpass','bandstop','notchreject'};

    for t = 1:numel(types)

        for f = 1:numel(families)

            H = create_frequency_filter( ...
                32,64,types{t},families{f},p);

            verifySize(testCase,H,[32 64]);

            verifyTrue(testCase, ...
                all(isfinite(H(:))));

            verifyGreaterThanOrEqual( ...
                testCase,min(H(:)),0);

            verifyLessThanOrEqual( ...
                testCase,max(H(:)),1);

        end
    end

end


function testNotchCenters(testCase)

    p = defaultParams();

    families = {'ideal','gaussian','butterworth'};

    for k = 1:numel(families)

        H = create_frequency_filter( ...
            32,32,'notchreject',families{k},p);

        verifyEqual(testCase,H(20,21),0, ...
            'AbsTol',1e-12);

        verifyEqual(testCase,H(14,13),0, ...
            'AbsTol',1e-12);

    end

end


function testNotchDC(testCase)

    p = defaultParams();

    H = create_frequency_filter( ...
        32,32,'notchreject','gaussian',p);

    verifyEqual(testCase,H(17,17),1);

end


function testMultipleNotches(testCase)

    p = defaultParams();

    p.centers = [
        4/32 3/32
        8/32 -5/32
    ];

    H = create_frequency_filter( ...
        32,32,'notchreject','gaussian',p);

    verifyEqual(testCase,H(20,21),0, ...
        'AbsTol',1e-12);

    verifyEqual(testCase,H(12,25),0, ...
        'AbsTol',1e-12);

end


function testConjugateSymmetry(testCase)

    p = defaultParams();

    H = create_frequency_filter( ...
        32,64,'notchreject','gaussian',p);

    U = custom_ifftshift2(H);

    rows = mod(-(0:31),32)+1;
    cols = mod(-(0:63),64)+1;

    verifyEqual(testCase,U,U(rows,cols), ...
        'AbsTol',1e-10);

end


function testIdentityFilter(testCase)

    rng(42);

    I = rand(32,32);

    R = apply_frequency_filter( ...
        I,ones(32));

    verifyEqual(testCase,R,I, ...
        'AbsTol',1e-10);

end


function testZeroFilter(testCase)

    I = rand(32,32);

    R = apply_frequency_filter( ...
        I,zeros(32));

    verifyEqual(testCase,R,zeros(32), ...
        'AbsTol',1e-12);

end


function testConstantLowpass(testCase)

    I = 0.5*ones(32,32);

    p = defaultParams();

    H = create_frequency_filter( ...
        32,32,'lowpass','gaussian',p);

    R = apply_frequency_filter(I,H);

    verifyEqual(testCase,R,I, ...
        'AbsTol',1e-10);

end


function testSingleMoireRemoval(testCase)

    I = 0.5*ones(32,32);

    p.A = 0.2;
    p.u = 4;
    p.v = 3;
    p.phase = 0;

    G = generate_moire(I,'single',p);

    params = defaultParams();

    H = create_frequency_filter( ...
        32,32,'notchreject', ...
        'gaussian',params);

    R = apply_frequency_filter(G,H);

    verifyLessThan(testCase, ...
        custom_mse(I,R),1e-20);

end


function testRGBSharedMask(testCase)

    I = rand(32,32,3);

    R = apply_frequency_filter( ...
        I,ones(32));

    verifyEqual(testCase,R,I, ...
        'AbsTol',1e-10);

end


function testRGBChannelMasks(testCase)

    I = rand(32,32,3);

    H = ones(32,32,3);

    H(:,:,2) = 0;

    R = apply_frequency_filter(I,H);

    verifyEqual(testCase,R(:,:,1), ...
        I(:,:,1),'AbsTol',1e-10);

    verifyEqual(testCase,R(:,:,2), ...
        zeros(32),'AbsTol',1e-10);

    verifyEqual(testCase,R(:,:,3), ...
        I(:,:,3),'AbsTol',1e-10);

end


function testPaddedImage(testCase)

    I = rand(17,23,3);

    R = apply_frequency_filter( ...
        I,ones(32));

    verifySize(testCase,R,[17 23 3]);

    verifyEqual(testCase,R,I, ...
        'AbsTol',1e-10);

end


function testPSNRIdentity(testCase)

    I = rand(16,16);

    verifyEqual(testCase, ...
        custom_psnr(I,I),Inf);

end


function testPSNRKnownValue(testCase)

    A = zeros(16,16);

    B = 0.1*ones(16,16);

    verifyEqual(testCase, ...
        custom_psnr(A,B),20, ...
        'AbsTol',1e-10);

end


function testSSIMIdentity(testCase)

    I = rand(32,32,3);

    verifyEqual(testCase, ...
        custom_ssim(I,I),1, ...
        'AbsTol',1e-10);

end
