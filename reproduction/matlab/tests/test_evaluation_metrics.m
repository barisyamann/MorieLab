
function tests = test_evaluation_metrics

    tests = functiontests(localfunctions);

end


function testRestorationImproved(testCase)

    I = zeros(16);
    G = 0.2*ones(16);
    R = 0.1*ones(16);

    e = evaluate_restoration(I,G,R);

    verifyEqual(testCase,e.Status,"Improved");

    verifyEqual(testCase,e.MSEReduction,75, ...
        'AbsTol',1e-10);

    verifyEqual(testCase,e.DeltaPSNR, ...
        10*log10(4),'AbsTol',1e-10);

end


function testRestorationDegraded(testCase)

    I = zeros(16);
    G = 0.1*ones(16);
    R = 0.2*ones(16);

    e = evaluate_restoration(I,G,R);

    verifyEqual(testCase,e.Status,"Degraded");

end


function testRestorationUnchanged(testCase)

    I = zeros(16);

    G = 0.1*ones(16);

    R = G-1e-14;

    e = evaluate_restoration(I,G,R);

    verifyEqual(testCase,e.Status,"Unchanged");

end


function testPerfectRestoration(testCase)

    I = rand(16);

    e = evaluate_restoration(I,I,I);

    verifyEqual(testCase,e.DeltaPSNR,0);

    verifyEqual(testCase,e.Status,"Unchanged");

end


function testExactDetection(testCase)

    truth = [16 12; 8 20]/256;

    e = evaluate_peak_detection( ...
        truth,truth,256,256,2);

    verifyEqual(testCase,e.TruePositive,2);

    verifyEqual(testCase,e.F1,1);

    verifyEqual(testCase, ...
        e.MeanLocalizationError,0, ...
        'AbsTol',1e-12);

end


function testConjugateDetection(testCase)

    truth = [16 12]/256;

    detected = -truth;

    e = evaluate_peak_detection( ...
        detected,truth,256,256,2);

    verifyEqual(testCase,e.TruePositive,1);

    verifyEqual(testCase,e.F1,1);

end


function testLocalizationError(testCase)

    truth = [16 12]/256;

    detected = [17 13]/256;

    e = evaluate_peak_detection( ...
        detected,truth,256,256,2);

    verifyEqual(testCase, ...
        e.MeanLocalizationError,sqrt(2), ...
        'AbsTol',1e-10);

end


function testFalsePositive(testCase)

    truth = [16 12]/256;

    detected = [16 12; 50 40]/256;

    e = evaluate_peak_detection( ...
        detected,truth,256,256,2);

    verifyEqual(testCase,e.TruePositive,1);

    verifyEqual(testCase,e.FalsePositive,1);

    verifyEqual(testCase,e.Precision,0.5);

end


function testFalseNegative(testCase)

    truth = [16 12; 8 20]/256;

    detected = [16 12]/256;

    e = evaluate_peak_detection( ...
        detected,truth,256,256,2);

    verifyEqual(testCase,e.FalseNegative,1);

    verifyEqual(testCase,e.Recall,0.5);

end


function testNoDetection(testCase)

    truth = [16 12]/256;

    e = evaluate_peak_detection( ...
        [],truth,256,256,2);

    verifyEqual(testCase,e.TruePositive,0);

    verifyEqual(testCase,e.FalseNegative,1);

    verifyEqual(testCase,e.F1,0);

end


function testDuplicateDetection(testCase)

    truth = [16 12]/256;

    detected = [16 12; -16 -12]/256;

    e = evaluate_peak_detection( ...
        detected,truth,256,256,2);

    verifyEqual(testCase,e.TruePositive,1);

    verifyEqual(testCase,e.FalsePositive,1);

end


function testMaximumMatching(testCase)

    truth = [10 10; 13 10]/256;

    detected = [11 10; 9 10]/256;

    e = evaluate_peak_detection( ...
        detected,truth,256,256,2);

    verifyEqual(testCase,e.TruePositive,2);

    verifyEqual(testCase,e.F1,1);

end


function testCircularFrequencyDistance(testCase)

    truth = [-127 20]/256;

    detected = [127 20]/256;

    e = evaluate_peak_detection( ...
        detected,truth,256,256,2);

    verifyEqual(testCase,e.TruePositive,1);

    verifyEqual(testCase, ...
        e.MeanLocalizationError,2, ...
        'AbsTol',1e-12);

end
