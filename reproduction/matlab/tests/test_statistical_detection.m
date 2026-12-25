function tests = test_statistical_detection
tests = functiontests(localfunctions);
end

function testRobustPowerLaw(t)
[~,~,~,~,r] = custom_frequency_grid(64,96);
P = 8./(r+1/64).^2.4;
P(abs(r-0.235)<0.010) = P(abs(r-0.235)<0.010)*300;
P(r==0) = 1e30;
[B,m] = fit_natural_spectrum(P,r);
verifyEqual(t,m.Beta,2.4,AbsTol=0.12);
verifyEqual(t,B(r==0),0);
verifyTrue(t,all(isfinite(B),'all'));
end

function testConjugateSinusoid(t)
n = 64;
[x,y] = meshgrid(0:n-1);
I = 0.5+0.15*cos(2*pi*(7*x+4*y)/n);
F = custom_fftshift2(custom_image_fft(I,'vectorized'));
[peaks,A] = detect_statistical_moire_peaks(F,adaptive_v6_default_params(),0.5);
d = evaluate_peak_detection([[peaks.FrequencyX]' [peaks.FrequencyY]'],[7 4]/n,n,n,1);
verifyEqual(t,d.TruePositive,1);
verifyEqual(t,numel(peaks),1);
verifyEqual(t,A.CombinedDetectionScore,A.CombinedDetectionScore( ...
    conjugate_indices(n),conjugate_indices(n)),AbsTol=1e-10);
end

function testZeroAndConstant(t)
p = adaptive_v6_default_params();
for c = [0 0.7]
    F = custom_fftshift2(custom_image_fft(c*ones(16,32),'vectorized'));
    [peaks,A] = detect_statistical_moire_peaks(F,p,0);
    verifyEmpty(t,peaks);
    verifyTrue(t,all(isfinite(A.StatisticalResidual),'all'));
end
end
