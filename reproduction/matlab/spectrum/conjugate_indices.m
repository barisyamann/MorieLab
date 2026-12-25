function idx = conjugate_indices(n)
% Map indices in fftshift-ordered bins to their additive inverse.
idx = mod(2*floor(n/2)-(0:n-1),n)+1;
end
