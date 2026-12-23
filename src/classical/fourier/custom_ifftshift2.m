
function original = custom_ifftshift2(F)
% CUSTOM_IFFTSHIFT2
% Restores the original frequency ordering.

M = size(F, 1);
N = size(F, 2);

if isempty(F) || ndims(F) > 3
    error('Invalid spectrum.');
end

rowIndices = mod( ...
    (0:M-1) + floor(M/2), M) + 1;

colIndices = mod( ...
    (0:N-1) + floor(N/2), N) + 1;

original = F(rowIndices, colIndices, :);

end
