function tests=test_v7
tests=functiontests(localfunctions);
end

function testShapeZeroAndIdentity(t)
X=texture(33,49);
c=v7_default_config("B"); c.strength=0;
verifyEqual(t,restore_moire_v7(X,c),X);
c.family="D"; c.branches=[];
verifyEqual(t,restore_moire_v7(X,c),X);
verifySize(t,restore_moire_v7(uint8(255*X),c),[33 49 3]);
verifyError(t,@()restore_moire_v7(cat(4,X,X),c),'MoireLab:V7:InvalidInput');
end

function testColorRoundTrip(t)
X=texture(33,49);
verifyEqual(t,v7_color(v7_color(X,false),true),X,AbsTol=3e-15);
end

function testHaarRoundTrip(t)
X=texture(33,49); X=X(:,:,1);
[A,H,V,D]=v7_haar(X);
verifyEqual(t,v7_haar(A,H,V,D,size(X)),X,AbsTol=2e-15);
end

function testCustomFFTAndOracle(t)
X=texture(32,64);
F=custom_image_fft(X,'vectorized');
verifyEqual(t,real(custom_image_ifft(F,size(X),'vectorized')),X,AbsTol=2e-14);
[~,H]=v7_oracle(X,X,1);
verifyGreaterThanOrEqual(t,min(H,[],'all'),0);
verifyLessThanOrEqual(t,max(H,[],'all'),1);
verifyEqual(t,H(1,1,:),ones(1,1,3));
verifyEqual(t,H,H([1,end:-1:2],[1,end:-1:2],:),AbsTol=1e-14);
end

function testSVDShrink(t)
verifyEqual(t,v7_svt(diag([4 2 1]),1.5),diag([2.5 .5 0]),AbsTol=1e-14);
verifyEqual(t,v7_svt(eye(3),2),zeros(3),AbsTol=1e-14);
end

function testADMMResidual(t)
[x,y]=meshgrid(0:31);
X=.15*cos(2*pi*x/8)+.1*cos(2*pi*y/16);
c=v7_default_config("A"); c.prior="moire"; c.iterations=25; c.tv=.04;
[R,H]=low_rank_decomposition(X,c);
verifyTrue(t,all(isfinite(R(:)))&&all(isfinite(H(:))));
verifyLessThan(t,norm(H(end,:)),norm(H(1,:)));
verifyLessThan(t,norm(H(end,:)),.015*sqrt(numel(X)));
end

function testOverlapAddConstant(t)
X=texture(23,39);
for p=[.25,.5,.75]
    verifyEqual(t,weighted_overlap_add(X,32,p,@(Z)Z),X,AbsTol=3e-15);
end
end

function testDeterminismAndFinite(t)
X=texture(33,49);
C=v7_candidates();
for c=C([1 3 5 9 11])
    R=restore_moire_v7(X,c);
    verifySize(t,R,size(X));
    verifyTrue(t,all(isfinite(R(:))));
    verifyGreaterThanOrEqual(t,min(R,[],'all'),0);
    verifyLessThanOrEqual(t,max(R,[],'all'),1);
    verifyEqual(t,R,restore_moire_v7(X,c));
end
end

function testConfidenceAndFusion(t)
X=texture(26,38);
c=v7_default_config("D");
C=v7_candidates();
c.branches=C([5 9]);
[R,M]=restore_moire_v7(X,c);
W=M.Weights;
verifyGreaterThanOrEqual(t,min(W,[],'all'),-eps);
verifyLessThanOrEqual(t,max(W,[],'all'),1);
verifyEqual(t,sum(W,3),ones(size(X,[1 2])),AbsTol=3e-15);
verifyLessThanOrEqual(t,max(abs(R-X),[],'all'),.2);
end

function testCleanConstant(t)
X=ones(32,48,3).*reshape([.36,.44,.52],1,1,3);
C=v7_candidates();
for c=C([1 3 5 9 11])
    verifyEqual(t,restore_moire_v7(X,c),X,AbsTol=3e-14);
end
end

function testPeriodicArtifact(t)
[x,~]=meshgrid(0:63);
G=.55*ones(64,64,3);
D=.14*cos(2*pi*x/8).*reshape([1,-.41,0],1,1,3);
c=v7_default_config("C"); c.window=64;
R=restore_moire_v7(G+D,c);
verifyLessThan(t,custom_mse(G,R),.98*custom_mse(G,G+D));
end

function X=texture(h,w)
[x,y]=meshgrid(0:w-1,0:h-1);
X=.5+cat(3,.2*cos(x/4)+.1*sin(y/5),.15*cos((x+y)/9),.2*cos(y/4)+.12*sin(x/4));
end
