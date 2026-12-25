function tests = test_adaptive_v6
tests = functiontests(localfunctions);
end

function testSwitchesAndReferenceEquivalence(t)
[x,y] = meshgrid(0:94,0:60);
I = 0.5+0.17*cos(2*pi*(8*x/128+4*y/64));
cfg = restoration_default_config('v6');
cfg.useStatisticalDetection = false;
cfg.useSpectralReconstruction = false;
[R,d] = restore_moire_image(I,cfg);
verifyEqual(t,R,restore_moire_image(I,restoration_default_config('v1_fft')),AbsTol=1e-12);
verifyFalse(t,isfield(d,'NaturalSpectrum'));
verifyFalse(t,isfield(d,'ReconstructedSpectrum'));
cfg.useStatisticalDetection = true;
cfg.useSpectralReconstruction = true;
[R,d] = restore_moire_image(I,cfg);
verifyTrue(t,isfield(d,'ReconstructedSpectrum'));
verifyLessThan(t,d.ImaginaryResidual,1e-10);
verifyEqual(t,restoration_default_config().algorithm,'v1_fft');
end

function testControlledRestoration(t)
[x,y] = meshgrid(0:63);
I = 0.5*ones(64);
G = I+0.18*cos(2*pi*(7*x+5*y)/64);
cfg = restoration_default_config();
cfg.algorithm = 'v6';
R = restore_moire_image(G,cfg);
verifyLessThan(t,custom_mse(I,R),custom_mse(I,G));
verifyEqual(t,restore_moire_image(I,cfg),I);
end
