function [R,d] = restore_atbf_reference(I)
% Independent adaptation of Varghese (2016), equations 3-15.
% Complex-neighbor minimum uses magnitudes and preserves the observed phase.
timer = tic;
t = tic;
F = custom_fftshift2(custom_image_fft(I,'vectorized'));
d.FourierTime = toc(t);
[M,N,C] = size(F);
t = tic;
[dx,dy] = meshgrid(-1:1);
[fx,fy] = meshgrid((1:N)-floor(N/2)-1,(1:M)-floor(M/2)-1);
ring = max(abs(fx),abs(fy));
dc = ring==0;
rm = conjugate_indices(M); cm = conjugate_indices(N);
gain = ones(M,N,C);
H = gain(:,:,1);
pairCount = zeros(C,1);
kernel = -ones(5); kernel(3,3) = 24;
[ordered,order] = sort(ring(:));
boundary = [find(diff(ordered)>0);numel(ring)];
for c = 1:C
    if c>1 && isequal(I(:,:,c),I(:,:,1))
        gain(:,:,c) = gain(:,:,1);
        pairCount(c) = pairCount(1);
        continue
    end
    A = abs(F(:,:,c));
    L = conv2(A,kernel,'same');
    values = sort(L(:));
    k = max(1,floor(0.01*numel(values)));
    lower = values(k); upper = values(end-k+1);
    E = min(1,max(0,(L-lower)/max(upper-lower,eps)));
    thresholds = E;
    restored = A;
    for shell = 2:numel(boundary)
        indices = order(boundary(shell-1)+1:boundary(shell));
        [row,col] = ind2sub([M,N],indices);
        rows = row+dy(:)'; cols = col+dx(:)';
        valid = rows>=1 & rows<=M & cols>=1 & cols<=N;
        lookup = sub2ind([M,N],max(1,min(M,rows)),max(1,min(N,cols)));
        inner = valid & ring(lookup)<ordered(boundary(shell));
        outer = valid & ~inner;
        previous = thresholds(lookup);
        previous(~inner) = 0;
        other = E(lookup);
        other(~outer) = -Inf;
        candidateThreshold = 1.8*min(sum(previous,2)./max(1,sum(inner,2)),max(other,[],2));
        thresholds(indices) = candidateThreshold;
        noisy = E(indices)>candidateThreshold & any(inner,2);
        neighbors = restored(lookup(noisy,:));
        neighbors(~inner(noisy,:)) = Inf;
        restored(indices(noisy)) = min(A(indices(noisy)),min(neighbors,[],2));
    end
    nz = A>0;
    H(nz) = restored(nz)./A(nz);
    H(~nz) = 1;
    H = (H+H(rm,cm))/2;
    H(dc)=1;
    gain(:,:,c) = H;
    pairCount(c) = nnz(H<1);
end
d.DetectionTime = toc(t);
[R,out] = apply_filter_to_spectrum(F,gain,size(I),'vectorized');
d.Runtime = toc(timer);
d.ReconstructionTime = out.ReconstructionTime;
d.MaskGenerationTime = NaN;
d.ImaginaryResidual = out.ImaginaryResidual;
d.ClippingRatio = out.ClippingRatio;
d.DetectedPeaks = [];
d.PeakCount = pairCount;
d.ConfidenceMap = [];
end
