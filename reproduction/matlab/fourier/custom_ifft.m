
function x = custom_ifft(X)
% CUSTOM_IFFT
% Inverse FFT using the conjugation identity.
%
% IFFT(X) = conj(FFT(conj(X))) / N
%
% Complexity: O(N log2(N))

if isempty(X) || ~isvector(X)
    error('Input must be a non-empty vector.');
end

N = length(X);

% Step 1: Complex conjugation
conjugatedSpectrum = conj(X);

% Step 2: Custom forward FFT
transformed = custom_fft(conjugatedSpectrum);

% Step 3: Complex conjugation
conjugatedOutput = conj(transformed);

% Step 4: Normalization
x = conjugatedOutput/N;

end
