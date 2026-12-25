function [peaks,A] = detect_moire_peaks_v2(Fs,params,A,score,eligible)
% Detect one representative of each conjugate pair in a centered spectrum.
if nargin < 2, params = advanced_moire_params(); end
if nargin < 3, A = analyze_moire_spectrum(Fs,params); end
if nargin < 4, score = A.Score; end
if nargin < 5, eligible = A.Residual > params.minResidual; end
[M,N] = size(Fs);
rm = conjugate_indices(M);
cm = conjugate_indices(N);
eligible = eligible & A.Valid & score>params.alpha;
eligible = eligible & eligible(rm,cm);
maxima = eligible;
for dy = -1:1
    for dx = -1:1
        if dx~=0 || dy~=0
            maxima = maxima & score>=circshift(score,[dy dx]);
        end
    end
end
A.ConfidenceMap = compute_peak_confidence(A,score,params.alpha);
A.Threshold = params.alpha;
A.CandidateMask = maxima;
ranking = score;
if params.useConfidenceScoring, ranking = A.ConfidenceMap; end
bins = find(maxima);
[~,order] = sort(ranking(bins),'descend');
peaks = struct('Row',{},'Column',{},'SymmetricRow',{},'SymmetricColumn',{}, ...
    'FrequencyX',{},'FrequencyY',{},'Strength',{},'Width',{},'WidthBins',{}, ...
    'Residual',{},'Confidence',{});
blocked = false(M,N);
[u,v] = meshgrid(1:N,1:M);
for k = order(:)'
    if numel(peaks)>=params.maxPeaks, break; end
    [row,col] = ind2sub([M N],bins(k));
    rr = rm(row); cc = cm(col);
    if blocked(row,col) || blocked(rr,cc), continue; end
    y = 0; x = 0;
    if params.useSubpixel && (rr~=row || cc~=col)
        [y,x] = refine_peak_subpixel(A.LogMagnitude,row,col);
    end
    width = estimate_support(A.Residual,row,col,params);
    p.Row = row; p.Column = col; p.SymmetricRow = rr; p.SymmetricColumn = cc;
    p.FrequencyX = mod((col-floor(N/2)-1+x)/N+0.5,1)-0.5;
    p.FrequencyY = mod((row-floor(M/2)-1+y)/M+0.5,1)-0.5;
    p.Strength = min(params.maxStrength,max(0,-expm1(-A.Residual(row,col))));
    p.Width = width/min(M,N); p.WidthBins = width;
    p.Residual = A.Residual(row,col); p.Confidence = A.ConfidenceMap(row,col);
    peaks(end+1) = p;
    blocked = blocked | periodic_distance(u,v,row,col,M,N)<=params.minPeakDistanceBins ...
        | periodic_distance(u,v,rr,cc,M,N)<=params.minPeakDistanceBins;
end
end

function d = periodic_distance(x,y,row,col,M,N)
d = hypot(mod(x-col+N/2,N)-N/2,mod(y-row+M/2,M)-M/2);
end

function width = estimate_support(R,row,col,p)
[M,N] = size(R);
r = min(floor(p.maxWidthBins),floor((min(M,N)-1)/2));
width = p.minWidthBins;
if r<1, return; end
[x,y] = meshgrid(-r:r);
distance = hypot(x,y);
values = R(mod(row-1+(-r:r),M)+1,mod(col-1+(-r:r),N)+1);
for k = 1:r
    width = max(p.minWidthBins,k);
    if mean(max(0,values(distance>k-1 & distance<=k))) <= p.widthFraction*R(row,col)
        break
    end
end
end
