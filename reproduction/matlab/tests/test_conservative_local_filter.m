function tests = test_conservative_local_filter
tests = functiontests(localfunctions);
end

function testZeroAndFullConfidence(t)
[x,y] = meshgrid(0:80,0:67);
I = 0.5+0.11*cos(2*pi*(0.12*x+0.001*x.^2+0.09*y));
p = conservative_local_filter();
p.MaximumWeight = 0;
[R,d] = conservative_local_filter(I,p);
verifyEqual(t,R,I);
verifyEqual(t,d.ConfidenceMap,zeros(68,81));
p.MaximumWeight = 1;
p.UseConfidence = false;
[R,d] = conservative_local_filter(I,p);
verifyEqual(t,d.ConfidenceMap,ones(68,81));
verifyEqual(t,R,min(1,max(0,I-d.AppliedCorrection)),AbsTol=1e-13);
verifyGreaterThan(t,min(d.ReconstructionWeights,[],'all'),0);
end

function testPeriodicAndConjugateNeighbors(t)
f = [0.49 0.1;-0.49 0.1;-0.49 -0.1;NaN NaN];
pos = [0 0;0 32;32 0;32 32];
score = compute_neighbor_frequency_confidence(f,pos,32,0.03);
verifyEqual(t,score,[1;0.5;0.5;0]);
verifyEqual(t,0.125*64,8);
end

function testControlledChirpAndCleanIdentity(t)
[x,y] = meshgrid(0:95);
I = 0.5*ones(96);
G = I+0.18*cos(2*pi*(0.13*x+0.00025*x.^2+0.09*y));
p = conservative_local_filter();
p.MinimumConfidence = 0.20;
[R,d] = conservative_local_filter(G,p);
verifyLessThan(t,custom_mse(I,R),custom_mse(I,G));
verifyLessThanOrEqual(t,max(d.ConfidenceMap,[],'all'),p.MaximumWeight);
verifyEqual(t,conservative_local_filter(I,p),I);
end
