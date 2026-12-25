function B = estimate_spectral_background_optimized(L,w,useNative)
% Exact periodic 2-D median, with an optional native sliding window.
if nargin < 3, useNative = true; end
validateattributes(L,{'numeric'},{'2d','real','finite','nonempty'});
validateattributes(w,{'numeric'},{'scalar','integer','positive','odd'});
[M,N] = size(L);
assert(w <= min(M,N),'Background window is too large.');
L = double(L);
if w==1
    B = L;
    return
end
if useNative && ~issparse(L) && exist('spectral_median_mex','file')==3
    B = spectral_median_mex(L,double(w));
    return
end
radius = floor(w/2);
[dy,dx] = ndgrid(-radius:radius,-radius:radius);
dy = dy(:)';
dx = dx(:)';
B = zeros(M,N);
batch = max(1,floor(2^18/w^2));
for first = 1:batch:numel(L)
    range = first:min(first+batch-1,numel(L));
    [row,col] = ind2sub([M,N],range(:));
    indices = mod(row-1+dy,M) + 1 + M*mod(col-1+dx,N);
    B(range) = median(L(indices),2);
end
end
