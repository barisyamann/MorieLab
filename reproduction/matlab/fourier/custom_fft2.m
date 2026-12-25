
function F = custom_fft2(I, method)
% CUSTOM_FFT2
% Computes 2D FFT using separable 1D transforms.
%
% Supported methods:
%   'recursive'
%   'iterative'
%   'vectorized'
%   'cached'
%
% Both image dimensions must be powers of two.

if nargin < 2
    method = 'iterative';
end

if isempty(I) || ~ismatrix(I) || ~isnumeric(I)
    error('Input must be a non-empty numeric matrix.');
end

I = double(I);

[M, N] = size(I);

% Validate radix-2 dimensions
if 2^nextpow2(M) ~= M || ...
        2^nextpow2(N) ~= N

    error('custom_fft2:InvalidSize', ...
        'Both dimensions must be powers of two.');
end

% Select the 1D FFT implementation
switch lower(method)

    case 'vectorized'
        F = custom_fft_vectorized(custom_fft_vectorized(I).').';
        return

    case 'cached'
        fftFunction = @custom_fft_cached;

    case 'recursive'
        fftFunction = @custom_fft;

    case 'iterative'
        fftFunction = @custom_fft_iterative;

    otherwise
        error('Unknown FFT method.');

end

% Allocate intermediate and output matrices
A = complex(zeros(M, N));

F = complex(zeros(M, N));

% Stage 1: Row-wise FFT
for y = 1:M

    A(y, :) = fftFunction(I(y, :));

end

% Stage 2: Column-wise FFT
for u = 1:N

    F(:, u) = fftFunction(A(:, u));

end

end
