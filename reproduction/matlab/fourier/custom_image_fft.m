
function [F, originalSize] = custom_image_fft(I, method)
% CUSTOM_IMAGE_FFT
% Handles grayscale and RGB images.
%
% Automatically applies radix-2 padding.
% Each color channel is transformed separately.

if nargin < 2
    method = 'iterative';
end

if isempty(I) || ~isnumeric(I) || ndims(I) > 3
    error('Invalid image input.');
end

I = double(I);

% Pad spatial dimensions
[padded, originalSize] = pad_to_power2(I);

M = size(padded, 1);
N = size(padded, 2);
C = size(padded, 3);

% Allocate complex spectrum
F = complex(zeros(M, N, C));

% Process individual channels
for c = 1:C

    F(:, :, c) = custom_fft2( ...
        padded(:, :, c), method);

end

end
