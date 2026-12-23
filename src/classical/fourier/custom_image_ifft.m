
function I = custom_image_ifft(F, originalSize, method)
% CUSTOM_IMAGE_IFFT
% Reconstructs multichannel images from
% unshifted Fourier spectra.
%
% Removes padding after reconstruction.

if nargin < 3
    method = 'iterative';
end

if isempty(F) || ~isnumeric(F) || ndims(F) > 3
    error('Invalid spectrum.');
end

M = size(F, 1);
N = size(F, 2);
C = size(F, 3);

reconstructed = complex(zeros(M, N, C));

% Reconstruct each channel
for c = 1:C

    reconstructed(:, :, c) = custom_ifft2( ...
        F(:, :, c), method);

end

% Restore original spatial dimensions
I = crop_to_original( ...
    reconstructed, originalSize);

end
