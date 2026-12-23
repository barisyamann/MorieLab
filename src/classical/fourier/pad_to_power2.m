
function [padded, originalSize] = pad_to_power2(I)
% PAD_TO_POWER2
% Pads the spatial dimensions to powers of two.
%
% Supports grayscale and multichannel images.

if isempty(I) || ~isnumeric(I) || ndims(I) > 3
    error('Invalid image input.');
end

originalSize = size(I);

M = size(I, 1);
N = size(I, 2);
C = size(I, 3);

% Calculate new dimensions
paddedM = 2^nextpow2(M);
paddedN = 2^nextpow2(N);

% Allocate padded image
padded = zeros( ...
    paddedM, paddedN, C, 'like', I);

% Copy original pixels
padded(1:M, 1:N, :) = I;

end
