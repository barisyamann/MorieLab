function tests = test_classical_extensions
tests = functiontests(localfunctions);
end

function testVectorizedRectangularComplex(t)
X = reshape(sin(1:256)+1i*cos((1:256)*0.13),32,8);
F = custom_fft2(X,'vectorized');
verifyEqual(t,F,fft2(X),'AbsTol',1e-11);
verifyEqual(t,custom_ifft2(F,'vectorized'),X,'AbsTol',1e-12);
verifyEqual(t,custom_fft2(X(1,:),'vectorized'),fft2(X(1,:)),'AbsTol',1e-12);
end

function testCacheHitAndClear(t)
clear_fourier_cache();
[original,first] = custom_fft_plan(32);
[duplicate,second] = custom_fft_plan(32);
verifyFalse(t,first);
verifyTrue(t,second);
verifyEqual(t,duplicate,original);
for n = 2.^(6:12), custom_fft_plan(n); end
[~,evicted] = custom_fft_plan(32);
verifyFalse(t,evicted);
clear_fourier_cache();
[~,cleared] = custom_fft_plan(32);
verifyFalse(t,cleared);
end

function testExactPeriodicMedian(t)
L = reshape(cos((1:1763)*0.523),41,43);
for width = [1 3 7 15]
    reference = estimate_spectral_background(L,width);
    verifyEqual(t,estimate_spectral_background_optimized(L,width),reference);
    verifyEqual(t,estimate_spectral_background_optimized(L,width,false),reference);
    repeated = round(10*L);
    verifyEqual(t,estimate_spectral_background_optimized(repeated,width), ...
        estimate_spectral_background(repeated,width));
end
end

function testOptimizedLegacyEquivalenceAndSpectrumReuse(t)
[x,y] = meshgrid(0:46,0:30);
G = 0.5+0.15*cos(2*pi*(8*x/64+7*y/32));
p = adaptive_default_params();
p.minResidual = 0.45;
[legacy,old] = adaptive_moire_filter(G,p);
F = custom_fftshift2(custom_image_fft(G,'vectorized'));
[optimized,new] = adaptive_moire_filter_optimized(G,p,F);
verifyEqual(t,new.Mask,old.Mask,'AbsTol',1e-10);
verifyEqual(t,optimized,legacy,'AbsTol',1e-11);
verifyEqual(t,new.FilteredSpectrum,F.*new.Mask,'AbsTol',1e-11);
end

function testOptimizedIdentityPreservesExactPixels(t)
I = reshape((1:60)/64,5,12);
p = adaptive_default_params();
p.maxPeaks = 0;
[R,d] = adaptive_moire_filter_optimized(I,p);
verifyEqual(t,R,I);
verifyEqual(t,d.ReconstructionTime,0);
verifyEqual(t,d.OriginalSpectrum,d.FilteredSpectrum);
end

function testParetoAndUnmetConstraints(t)
verifyEqual(t,compute_pareto_front([1 3;2 1;1 1;NaN 8;1 3]), ...
    logical([1;1;0;0;1]));
n = optimization_default_config();
T = array2table([5 .8 .9 .88 1 0 10; 3 .75 .7 .96 1 0 15], ...
    'VariableNames',{'MeanDeltaPSNR','F1','Recall','Precision','MeanCleanSSIM','DegradationRate','MeanTime_ms'});
[best,~,eligible] = select_best_parameters(T,n.constraints);
verifyEqual(t,eligible,[false;true]);
verifyEqual(t,best.Balanced,2);
verifyEqual(t,best.PSNR,1);
best = select_best_parameters(T(1,:),n.constraints);
verifyEmpty(t,best.Balanced);
end

function testRadialAndScaleEstimators(t)
[~,~,~,~,D] = custom_frequency_grid(32,32);
L = 2-round(32*D)/32;
[B,S] = estimate_radial_background(L);
verifyEqual(t,L,B);
verifyEqual(t,S.MAD,zeros(height(S),1));
for fusion = ["maximum","mean","weighted","confidence"]
    [B,R,Z] = estimate_multiscale_background(ones(9,12),true(9,12),[3 7 15],fusion);
    verifyEqual(t,B,ones(9,12),'AbsTol',1e-14);
    verifyEqual(t,R,zeros(9,12),'AbsTol',1e-14);
    verifyEqual(t,Z,zeros(9,12),'AbsTol',1e-14);
end
end

function testHannAndSubpixelWrap(t)
w = custom_hann_window(16);
verifyEqual(t,w,flipud(w),'AbsTol',1e-14);
verifyEqual(t,w([1 end]),[0;0],'AbsTol',1e-14);
[~,width] = custom_window_response(w);
verifyGreaterThan(t,width,1.5);
L = zeros(5,7);
L(1,[7 1 2]) = -([-1 0 1]-0.32).^2-0.24^2;
L([5 2],1) = -([ -1 1]+0.24).^2-0.32^2;
[dy,dx] = refine_peak_subpixel(L,1,1);
verifyEqual(t,[dy dx],[-0.24 0.32],'AbsTol',1e-12);
verifyEqual(t,refine_peak_subpixel(ones(4),1,1),0);
end

function testToroidalConnectedComponents(t)
mask = false(7,9);
mask([1 end],[1 end]) = true;
mask(4,4) = true;
C = custom_connected_components(mask);
verifyEqual(t,sort(cellfun(@numel,C)),[1;4]);
end

function testEllipseMaskSymmetryAndNyquist(t)
p = advanced_moire_params();
p.maskType = 'elliptical';
r = struct('FrequencyX',-.5,'FrequencyY',0,'SigmaX',3, ...
    'SigmaY',1,'Orientation',pi/4,'Strength',0.8);
for family = ["gaussian","butterworth"]
    p.family = char(family);
    H = create_elliptical_notch_mask(16,32,r,p);
    verifyEqual(t,H,H(conjugate_indices(16),conjugate_indices(32)));
    verifyEqual(t,H(9,1),0.2,'AbsTol',1e-12);
    verifyEqual(t,H(9,17),1);
    verifyGreaterThanOrEqual(t,min(H(:)),0);
    verifyLessThanOrEqual(t,max(H(:)),1);
end
end

function testAnisotropicRegionOrientation(t)
p = advanced_moire_params();
[x,y] = meshgrid(1:32);
A.Residual = exp(-((x-9)/4).^2-((y-12)/1.2).^2)*6;
A.Valid = true(32);
A.Score = 2*A.Residual;
peak = struct('Row',12,'Column',9,'SymmetricRow',22,'SymmetricColumn',25, ...
    'Residual',6,'WidthBins',1,'FrequencyX',-.25,'FrequencyY',-.15625);
region = detect_spectral_regions(A,peak,p);
verifyGreaterThan(t,region.SigmaX,region.SigmaY);
verifyEqual(t,abs(cos(region.Orientation)),1,'AbsTol',1e-12);
end

function testOverlapAddIdentityAndCoverage(t)
image = reshape(mod(1:3762,53)/52,33,38,3);
p = advanced_moire_params();
p.maxPeaks = 0;
for overlap = [0.25 0.5 0.75]
    [R,d] = local_adaptive_moire_filter(image,p,16,overlap);
    verifyEqual(t,R,image);
    verifyGreaterThan(t,min(d.ReconstructionWeights(:)),0);
    verifyEqual(t,d.ConfidenceMap,zeros(33,38));
end
[padded,layout] = pad_image_for_blocks(image,16,0.25);
verifyEqual(t,padded(layout.Rows,layout.Columns,:),image);
end

function testOverlapAddNumericalIdentity(t)
I = reshape((1:35)/40,5,7);
[padded,layout] = pad_image_for_blocks(I,8,0.25);
w = custom_hann_window2d(8,8).^2;
A = zeros(size(padded)); B = A;
for k = 1:size(layout.Coordinates,1)
    rows = layout.Coordinates(k,1)+(0:7);
    cols = layout.Coordinates(k,2)+(0:7);
    A(rows,cols) = A(rows,cols)+padded(rows,cols).*w;
    B(rows,cols) = B(rows,cols)+w;
end
verifyEqual(t,reconstruct_overlap_add(A,B,layout),I,'AbsTol',1e-14);
verifyEqual(t,reconstruct_overlap_add(0.5*B,B,layout),0.5*ones(size(I)));
end

function testLocalAndGlobalReduceControlledPeriodicError(t)
[x,y] = meshgrid(0:63);
I = 0.5*ones(64);
G = I+0.2*cos(2*pi*(8*x+6*y)/64);
globalConfig = restoration_default_config('v3');
localConfig = restoration_default_config('v4');
localConfig.blockSize = 32;
for config = [globalConfig localConfig]
    [R,d] = restore_moire_image(G,config);
    verifyLessThan(t,custom_mse(I,R),custom_mse(I,G));
    verifyLessThan(t,d.ImaginaryResidual,1e-10);
end
end

function testColorRoundTripAndIndividuallyGatedJointDetection(t)
rgb = reshape(mod((1:576)*23,257)/256,12,16,3);
verifyEqual(t, custom_ycbcr2rgb(custom_rgb2ycbcr(rgb)),rgb,'AbsTol',1e-14);
[x,y] = meshgrid(0:31);
rgb = 0.5*ones(32,32,3);
rgb(:,:,1) = rgb(:,:,1)+0.15*cos(2*pi*(5*x+7*y)/32);
config = restoration_default_config('v2');
config.parameters.channelFusion = 'maximum';
[R,d] = restore_moire_image(rgb,config);
verifyGreaterThan(t,d.PeakCount(1),0);
verifyEqual(t,d.PeakCount(2:3),[0;0]);
verifyEqual(t,R(:,:,2:3),rgb(:,:,2:3),'AbsTol',1e-12);
end

function testFusionWeightsAndConjugateVariation(t)
G = ones(2,2,3);
L = zeros(2,2,3);
[R,W] = fuse_global_local_results(G,L,0.5,[0 0.5;0.25 1]);
verifyEqual(t,R,repmat(1-W,1,1,3));
verifyEqual(t,W(1,:),[0 0.5]);
verifyEqual(t,compute_spatial_variation_score([.1 .2;-.1 -.2;.1 .2]),0,'AbsTol',1e-14);
end

function testDatasetSourceIsolation(t)
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
D = readtable(fullfile(root,'data','synthetic_v2','metadata.csv'),TextType='string');
verifyEqual(t,height(D),336);
verifyEqual(t,numel(unique(D.ID)),336);
sources = unique(D(:,{'SourceID','Split'}));
verifyEqual(t,height(sources),numel(unique(sources.SourceID)));
verifyEqual(t,sum(D.Split=="validation"),48);
verifyEqual(t,sum(D.Split=="test"),72);
end

function testReplicatedChannelsHaveEquivalentRestoration(t)
[x,y] = meshgrid(0:47,0:31);
G = 0.5+0.15*sin(2*pi*(8*x/64+7*y/32));
c = restoration_default_config('v3');
c.parameters.channelFusion = 'mean';
[A,a] = restore_moire_image(G,c);
[B,b] = restore_moire_image(repmat(G,1,1,3),c);
verifyEqual(t,B,repmat(A,1,1,3),'AbsTol',1e-12);
verifyEqual(t,b.Mask,repmat(a.Mask,1,1,3),'AbsTol',1e-12);
verifyEqual(t,b.PeakCount,repmat(a.PeakCount,3,1));
end

function testOverlapAddLocalizedChirp(t)
[x,y] = meshgrid(0:63);
I = 0.48+0.03*x/63;
envelope = exp(-((x-31).^2+(y-35).^2)/(2*14^2));
G = I+0.16*envelope.*cos(2*pi*(0.15*x+0.07*y+0.00035*x.^2));
config = restoration_default_config('v4');
config.blockSize = 32;
[R,d] = restore_moire_image(G,config);
verifyLessThan(t,custom_mse(I,R),custom_mse(I,G));
verifyLessThan(t,d.ImaginaryResidual,1e-10);
verifyGreaterThan(t,max(d.ConfidenceMap(:)),0);
verifyLessThanOrEqual(t,max(d.ConfidenceMap(:)),1);
end

function testSeparableSSIMMatchesTwoDimensionalGaussian(t)
I = reshape(mod(1:537,97)/96,3,179)';
I = repmat(I,1,5);
R = 0.9*I+0.03;
[q,p] = meshgrid(-5:5);
W = exp(-(q.^2+p.^2)/(2*1.5^2));
W = W/sum(W(:));
mI = conv2(I,W,'valid');
mR = conv2(R,W,'valid');
vI = max(conv2(I.^2,W,'valid')-mI.^2,0);
vR = max(conv2(R.^2,W,'valid')-mR.^2,0);
co = conv2(I.*R,W,'valid')-mI.*mR;
map = ((2*mI.*mR+0.01^2).*(2*co+0.03^2))./ ...
    ((mI.^2+mR.^2+0.01^2).*(vI+vR+0.03^2));
[score,observed] = custom_ssim(I,R);
verifyEqual(t,observed,map,'AbsTol',1e-12);
verifyEqual(t,score,mean(map(:)),'AbsTol',1e-12);
end
