function tests = test_spectral_reconstruction
tests = functiontests(localfunctions);
end

function testWrappedMedianExcludesBothPeaks(t)
A = 2*ones(8,8);
A(4,1) = 40; A(6,1) = 40;
mask = false(8,8); mask(4,1) = true;
B = estimate_clean_spectral_magnitude(A,mask,2);
verifyEqual(t,B([4 6],1),[2;2]);
verifyEqual(t,B(4,8),2);
end

function testReplacementLimitsAndSymmetry(t)
F = complex(2*ones(8,8));
F(4,1) = 40+30i;
F(6,1) = conj(F(4,1));
F(5,5) = 101;
suspect = false(8,8); suspect(4,1) = true; suspect(5,5) = true;
[identity,~,gain] = apply_spectral_reconstruction(F,zeros(8),suspect);
verifyEqual(t,identity,F);
verifyEqual(t,gain,ones(8));
[R,~,gain] = apply_spectral_reconstruction(F,ones(8),suspect);
verifyEqual(t,abs(R(4,1)),2,AbsTol=1e-12);
verifyEqual(t,R(5,5),F(5,5));
verifyEqual(t,R,conj(R(conjugate_indices(8),conjugate_indices(8))));
verifyEqual(t,angle(R(4,1)),angle(F(4,1)),AbsTol=1e-12);
[~,d] = apply_filter_to_spectrum(F,gain,[8 8],'vectorized',false);
verifyLessThan(t,d.ImaginaryResidual,1e-12);
end

function testIndependentATBFReference(t)
I = 0.45*ones(32,64);
verifyEqual(t,restore_atbf_reference(I),I,AbsTol=1e-12);
[x,y] = meshgrid(0:63,0:31);
[R,d] = restore_atbf_reference(I+0.11*cos(2*pi*(x/8+y/8)));
verifyTrue(t,all(isfinite(R),'all'));
verifyLessThan(t,d.ImaginaryResidual,1e-10);
end
