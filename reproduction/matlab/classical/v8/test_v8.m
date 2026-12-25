function tests=test_v8
tests=functiontests(localfunctions);
end

function testOffsetAndResidualClosure(t)
X=texture(64);
Y=X+reshape([.07,-.06,.03],1,1,3);
[~,R]=v8_oracle_suite(X,Y);
verifyEqual(t,R{2},Y,AbsTol=1e-12);
D=X-Y;
verifyEqual(t,mean(D.^2,[1 2]),mean(D,[1 2]).^2+var(D,1,[1 2]),AbsTol=1e-12);
end

function testSubpixelShift(t)
Y=texture(80);
X=v8_shift(Y,1.25,-.625);
[dx,dy,before,after]=v8_estimate_shift(X,Y);
verifyEqual(t,[dx dy],[-1.25 .625],AbsTol=.1875);
verifyLessThan(t,after,before);
end

function testPhaseLimits(t)
X=texture(64);
Y=v8_shift(X,.7,-.3);
[R,H]=v8_bounded_phase_oracle(X,Y,1.5,pi/6);
verifyEqual(t,H(1,1,:),ones(1,1,3));
verifyLessThanOrEqual(t,max(abs(H),[],'all'),1.5+1e-12);
verifyLessThanOrEqual(t,max(abs(angle(H)),[],'all'),pi/6+1e-12);
verifyEqual(t,H,conj(H([1,end:-1:2],[1,end:-1:2],:)),AbsTol=1e-13);
verifyEqual(t,size(X),size(R));
verifyTrue(t,all(isfinite(R(:))));
end

function testAllGainsAndEnergy(t)
X=texture(64); X=X(:,:,1);
rng(801);
X=X+.008*randn(size(X));
C=v8_configs();
for c=C(5:8)
    [R,H,d]=v8_spectral_plane(X,c);
    verifyEqual(t,H,H([1,end:-1:2],[1,end:-1:2]),AbsTol=1e-12);
    verifyEqual(t,H(1,1),1);
    verifyGreaterThanOrEqual(t,min(H(:)),0);
    verifyLessThanOrEqual(t,max(H(:)),c.cap+1e-12);
    verifyLessThanOrEqual(t,d.RelativeACCorrection,c.energyLimit+1e-12);
    verifyLessThan(t,d.Imaginary,1e-10);
    verifyEqual(t,mean(R,'all'),mean(X,'all'),AbsTol=1e-12);
end
end

function testConstantAndOddDimensions(t)
C=v8_configs();
X=repmat(reshape([.31,.49,.64],1,1,3),35,47,1);
for c=C([1 3 5 11])
    verifyEqual(t,restore_moire_v8(X,c),X,AbsTol=3e-13);
end
X=texture(55); X=X(:,1:49,:);
for c=C([1 5 9 11])
    R=restore_moire_v8(X,c);
    verifySize(t,R,size(X));
    verifyTrue(t,all(isfinite(R(:)))&&all(R(:)>=0 & R(:)<=1));
    verifyEqual(t,R,restore_moire_v8(X,c));
    verifyLessThanOrEqual(t,max(abs(R(:)-X(:))),c.maxCorrection+1e-12);
end
end

function testNoiseAndStepRinging(t)
C=v8_configs();
rng(34);
X=.45+.01*randn(64,64);
step=.3+.4*repmat((1:64)>32,64,1);
for c=C(5:8)
    R=v8_spectral_plane(X,c);
    verifyLessThan(t,std(R(:))/std(X(:)),1.19);
    Q=v8_spectral_plane(step,c);
    verifyLessThan(t,max(abs(Q(:)-step(:))),.10);
end
end

function X=texture(n)
[x,y]=meshgrid(1:n);
X=.45+cat(3,.15*cos(x/7)+.13*sin((x+y)/11),.15*sin(y/4),.18*cos((x+2*y)/8));
end
