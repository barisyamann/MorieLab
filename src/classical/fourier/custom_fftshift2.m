
function shifted = custom_fftshift2(F)
% CUSTOM_FFTSHIFT2
% Centers the zero-frequency component.
%
% Supports even and odd spatial dimensions.
% Only the first two dimensions are shifted.

M = size(F, 1);
N = size(F, 2);

if isempty(F) || ndims(F) > 3
    error('Invalid spectrum.');
end

% Generate shifted zero-based indices
rowIndices = mod( ...
    (0:M-1) + ceil(M/2), M);

colIndices = mod( ...
    (0:N-1) + ceil(N/2), N);

% Convert to MATLAB indexing
rowIndices = rowIndices + 1;
colIndices = colIndices + 1;

% Rearrange the spectrum
shifted = F(rowIndices, colIndices, :);

end
