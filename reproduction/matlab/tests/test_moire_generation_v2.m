
function tests = test_moire_generation_v2

    tests = functiontests(localfunctions);

end


function testAllModels(testCase)

    I = 0.5*ones(128,128,3);

    modes = { ...
        'single','multi','spatial', ...
        'color','multiplicative', ...
        'offbin','localized','curved'};

    for k = 1:numel(modes)

        p = sample_moire_params_v2( ...
            modes{k},'moderate');

        [G,P,meta] = ...
            generate_moire_v2(I,modes{k},p);

        verifySize(testCase,G,size(I));
        verifySize(testCase,P,size(I));

        verifyTrue(testCase,all(isfinite(G(:))));

        verifyGreaterThanOrEqual( ...
            testCase,min(G(:)),0);

        verifyLessThanOrEqual( ...
            testCase,max(G(:)),1);

        verifyGreaterThan(testCase,meta.MSE,0);

    end

end


function testMildAmplitude(testCase)

    p = sample_moire_params_v2( ...
        'single','mild');

    verifyGreaterThanOrEqual(testCase,p.A,0.02);
    verifyLessThanOrEqual(testCase,p.A,0.05);

end


function testModerateAmplitude(testCase)

    p = sample_moire_params_v2( ...
        'single','moderate');

    verifyGreaterThanOrEqual(testCase,p.A,0.06);
    verifyLessThanOrEqual(testCase,p.A,0.12);

end


function testSevereAmplitude(testCase)

    p = sample_moire_params_v2( ...
        'single','severe');

    verifyGreaterThanOrEqual(testCase,p.A,0.14);
    verifyLessThanOrEqual(testCase,p.A,0.22);

end


function testOffBinFrequency(testCase)

    p = sample_moire_params_v2( ...
        'offbin','moderate');

    verifyGreaterThan(testCase, ...
        abs(p.u-round(p.u)),0.1);

    verifyGreaterThan(testCase, ...
        abs(p.v-round(p.v)),0.1);

end


function testOffBinFormula(testCase)

    I = 0.5*ones(128);

    p = sample_moire_params_v2( ...
        'offbin','moderate');

    p.u = 16.37;
    p.v = 12.42;
    p.A = 0.1;
    p.phase = 0;

    [G,P] = generate_moire_v2(I,'offbin',p);

    verifyEqual(testCase,P(1,1),0.1, ...
        'AbsTol',1e-12);

    verifyEqual(testCase,G(1,1),0.6, ...
        'AbsTol',1e-12);

    verifyEqual(testCase,G,I+P, ...
        'AbsTol',1e-12);

end


function testLocalizedEnvelope(testCase)

    I = 0.5*ones(128);

    p = sample_moire_params_v2( ...
        'localized','moderate');

    p.A = 0.1;
    p.u = 8;
    p.v = 4;
    p.phase = 0;

    p.centerX = 0.5;
    p.centerY = 0.5;

    p.sigmaX = 0.1;
    p.sigmaY = 0.1;

    [~,P] = generate_moire_v2( ...
        I,'localized',p);

    verifyEqual(testCase,P(65,65),0.1, ...
        'AbsTol',1e-12);

    verifyLessThan(testCase, ...
        abs(P(1,1)),1e-10);

end


function testCurvedZeroCurvature(testCase)

    I = 0.5*ones(128);

    p = sample_moire_params_v2( ...
        'curved','moderate');

    p.curvature = 0;

    G1 = generate_moire_v2(I,'curved',p);

    G2 = generate_moire_v2(I,'single',p);

    verifyEqual(testCase,G1,G2, ...
        'AbsTol',1e-12);

end


function testZeroAmplitude(testCase)

    I = rand(128,128,3);

    modes = {'offbin','localized','curved'};

    for k = 1:numel(modes)

        p = sample_moire_params_v2( ...
            modes{k},'moderate');

        p.A = 0;

        G = generate_moire_v2(I,modes{k},p);

        verifyEqual(testCase,G,I);

    end

end


function testReproducibility(testCase)

    rng(42);

    p1 = sample_moire_params_v2( ...
        'localized','severe');

    rng(42);

    p2 = sample_moire_params_v2( ...
        'localized','severe');

    verifyEqual(testCase,p1,p2);

end


function testMultiUniquePairs(testCase)

    for trial = 1:20

        p = sample_moire_params_v2( ...
            'multi','moderate');

        for i = 1:numel(p.u)

            for j = i+1:numel(p.u)

                direct = ...
                    p.u(i)==p.u(j) && ...
                    p.v(i)==p.v(j);

                conjugate = ...
                    p.u(i)==-p.u(j) && ...
                    p.v(i)==-p.v(j);

                verifyFalse(testCase, ...
                    direct || conjugate);

            end

        end

    end

end


function testMetadataConsistency(testCase)

    I = 0.5*ones(128,128,3);

    p = sample_moire_params_v2( ...
        'offbin','moderate');

    [G,~,meta] = generate_moire_v2( ...
        I,'offbin',p);

    verifyEqual(testCase,meta.MSE, ...
        custom_mse(I,G),'AbsTol',1e-12);

    verifyEqual(testCase,meta.PSNR, ...
        custom_psnr(I,G),'AbsTol',1e-12);

    verifyEqual(testCase, ...
        meta.EffectiveNoiseRMS^2, ...
        meta.MSE,'AbsTol',1e-12);

end


function testClipping(testCase)

    I = 0.98*ones(128);

    p = sample_moire_params_v2( ...
        'offbin','severe');

    p.A = 0.2;

    [G,~,meta] = generate_moire_v2( ...
        I,'offbin',p);

    verifyGreaterThan( ...
        testCase,meta.ClippingRatio,0);

    verifyLessThanOrEqual( ...
        testCase,max(G(:)),1);

end


function testSourceSplit(testCase)

    folder = tempname;
    mkdir(folder);

    cleanup = onCleanup( ...
        @()rmdir(folder,'s'));

    for k = 1:10

        filename = sprintf('image_%02d.png',k);

        imwrite(uint8(k*20*ones(16)), ...
            fullfile(folder,filename));

    end

    manifest = split_source_images( ...
        folder,[0.70 0.15 0.15],42);

    verifyEqual(testCase,height(manifest),10);

    verifyEqual(testCase, ...
        sum(manifest.Split=="train"),7);

    verifyEqual(testCase, ...
        sum(manifest.Split=="validation"),1);

    verifyEqual(testCase, ...
        sum(manifest.Split=="test"),2);

    verifyEqual(testCase, ...
        numel(unique(manifest.SourceID)),10);

end


function testSourceSplitReproducibility(testCase)

    folder = tempname;
    mkdir(folder);

    cleanup = onCleanup( ...
        @()rmdir(folder,'s'));

    for k = 1:10

        imwrite(uint8(k*ones(16)), ...
            fullfile(folder, ...
            sprintf('image_%02d.png',k)));

    end

    A = split_source_images( ...
        folder,[0.70 0.15 0.15],42);

    B = split_source_images( ...
        folder,[0.70 0.15 0.15],42);

    verifyEqual(testCase,A,B);

end
