
function I = custom_ifft2(F, method)
% CUSTOM_IFFT2
% Computes inverse 2D FFT using the
% complex conjugation identity.
%
% IFFT2(F) = conj(FFT2(conj(F))) / (M*N)

if nargin < 2
    method = 'iterative';
end

if isempty(F) || ~ismatrix(F) || ~isnumeric(F)
    error('Input must be a non-empty numeric matrix.');
end

[M, N] = size(F);

% Step 1: Complex conjugation
F_conjugated = conj(F);

% Step 2: Custom 2D FFT
transformed = custom_fft2( ...
    F_conjugated, method);

% Step 3: Complex conjugation
reconstructed = conj(transformed);

% Step 4: Normalization
I = reconstructed/(M*N);

end
