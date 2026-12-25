function T = benchmark_local_fft_diagnostics(folder)
% Controlled oracle and blind runs. Oracle data never enters restore_moire_image.
if nargin < 1, folder = create_experiment_directory('outputs/classical_v6','local_diagnostic'); end
state = rng; cleanup = onCleanup(@()rng(state)); rng(2026,'twister');
previousRng = rng;
cleanup = onCleanup(@()rng(previousRng));
rng(2026,'twister');
n = 128;
[x,y] = meshgrid((0:n-1)/n);
I = 0.45+0.11*sin(2*pi*3*x)+0.09*cos(2*pi*2*y);
q = local_filter_default_params();
q.maskType = 'circular';
q.alpha = 9;
q.maxPeaks = 2;
q.maxWidthBins = 3;
rows = struct([]);
for model = ["single","localized","spatial"]
    truth = sample_moire_params_v2(model,'moderate');
    truth.u = 19; truth.v = 14; truth.A = 0.13; truth.phase = 0.2;
    truth.chirpX = 9; truth.chirpY = -6;
    G = generate_moire_v2(I,model,truth);
    for side = [64 128]
        for run = ["A","B","C","D"]
            p = q;
            fixed = run=="A" || run=="C";
            oracle = run=="A" || run=="B";
            if fixed, p.fixedNotchBins = 1.2; end
            op = [];
            if oracle
                op = @(block,w,pos)oracle_block(block,p,w,pos,truth,model,n);
            end
            [R,d] = local_adaptive_moire_filter(G,p,side,0.5,op,false);
            raw = R;
            R = min(max(R,0),1);
            e = evaluate_restoration(I,G,R);
            row = struct('Model',model,'Run',run,'Oracle',oracle,'FixedNotch',fixed, ...
                'BlockSize',side,'Overlap',0.5,'Hann',true,'MinimumDenominator',min(d.ReconstructionWeights,[],'all'), ...
                'ClippedFraction',mean(raw(:)<0 | raw(:)>1),'MeanChange',mean(raw-G,'all'), ...
                'ImaginaryResidual',d.ImaginaryResidual,'DeltaPSNR',e.DeltaPSNR,'DeltaSSIM',e.DeltaSSIM, ...
                'Runtime_ms',1000*d.ExecutionTime,'DetectedPairs',d.PeakCount);
            if isempty(rows), rows=row; else, rows(end+1)=row; end
        end
    end
end
T = struct2table(rows);
writetable(T,fullfile(folder,'local_fft_diagnostics.csv'));
writetable(T(T.Oracle,:),fullfile(folder,'oracle_diagnostics.csv'));
save(fullfile(folder,'local_fft_diagnostics.mat'),'T','q');
end

function [R,d] = oracle_block(I,p,w,position,truth,model,n)
b = size(I,1);
base = sum(I.*w,'all')/sum(w,'all');
t = tic;
F = custom_fftshift2(custom_image_fft((I-base).*w,p.fftMethod));
d.FourierTime = toc(t);
t = tic;
f = [truth.u,truth.v]/n;
if model=="spatial"
    xy = (fliplr(position)+(b-1)/2-1)/n;
    f = f+2*[truth.chirpX,truth.chirpY].*xy/n;
end
[~,~,fx,fy] = custom_frequency_grid(b,b);
fxDist = mod(fx-f(1)+0.5,1)-0.5;
fyDist = mod(fy-f(2)+0.5,1)-0.5;
dist = hypot(fxDist,fyDist);
[~,id] = min(dist(:));
A = analyze_moire_spectrum(F,p);
% Estimate the bandwidth at the oracle bin using the same support rule as blind V2.
[rr,cc] = ind2sub([b b],id);
ri = conjugate_indices(b);
forced = zeros(b);
forced(rr,cc) = p.alpha+1;
forced(ri(rr),ri(cc)) = p.alpha+1;
[peaks,~] = detect_moire_peaks_v2(F,p,A,forced,forced>0);
if isempty(peaks), peaks = struct('WidthBins',1); end
width = peaks(1).WidthBins;
if isfield(p,'fixedNotchBins'), width=p.fixedNotchBins; end
peak = struct('FrequencyX',f(1),'FrequencyY',f(2),'Strength',p.maxStrength,'Width',width/b,'Confidence',1);
d.DetectionTime = toc(t);
t = tic;
mask = create_adaptive_notch_mask(b,b,peak,p);
d.MaskGenerationTime = toc(t);
t = tic;
[R,z] = apply_filter_to_spectrum(F,mask,size(I),p.fftMethod,false);
R = R+base*w;
d.FilteringTime = max(0,toc(t)-z.ReconstructionTime);
d.ReconstructionTime = z.ReconstructionTime;
d.ImaginaryResidual = z.ImaginaryResidual;
d.DetectedPeaks = {peak}; d.Regions = {[]}; d.PeakCount = 1; d.Confidence = 1;
d.OriginalSpectrum = F; d.FilteredSpectrum = z.FilteredSpectrum;
end
