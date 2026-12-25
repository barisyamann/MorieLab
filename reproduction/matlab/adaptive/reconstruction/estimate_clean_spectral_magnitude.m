function B = estimate_clean_spectral_magnitude(A,suspect,windowRadius)
% Per-bin median from wrapped, unmasked neighbors. Missing support uses identity.
if nargin < 3, windowRadius = 3; end
validateattributes(A,{'numeric'},{'real','finite','nonnegative','2d','nonempty'});
validateattributes(windowRadius,{'numeric'},{'scalar','integer','positive','finite'});
assert(isequal(size(A),size(suspect)),'Suspicious region dimensions differ.');
[M,N] = size(A);
rm = conjugate_indices(M);
cm = conjugate_indices(N);
suspect = logical(suspect) | logical(suspect(rm,cm));
exclude = suspect;
exclude(floor(M/2)+1,floor(N/2)+1) = true;
B = A;
for idx = find(suspect)'
    [row,col] = ind2sub([M N],idx);
    rows = unique(mod(row-1+(-windowRadius:windowRadius),M)+1);
    cols = unique(mod(col-1+(-windowRadius:windowRadius),N)+1);
    neighborhood = A(rows,cols);
    good = ~exclude(rows,cols);
    if nnz(good)>=3
        B(idx) = median(neighborhood(good));
    end
end
% Both members use the same attenuation even under FFT roundoff.
mirrored = B(rm,cm);
B(suspect) = (B(suspect)+mirrored(suspect))/2;
end
