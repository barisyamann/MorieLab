
function X = custom_fft(x)
% CUSTOM_FFT
% Recursive radix-2 Cooley-Tukey FFT.
%
% Complexity: O(N log2(N))
% Input length must be a power of two.

if isempty(x) || ~isvector(x)
    error('Input must be a non-empty vector.');
end

isColumn = iscolumn(x);

x = double(x(:).');

N = length(x);

% Radix-2 length validation
if 2^nextpow2(N) ~= N
    error('custom_fft:InvalidLength', ...
        'Input length must be a power of two.');
end

X = fft_recursive(x);

if isColumn
    X = X.';
end

end


function X = fft_recursive(x)

N = length(x);

% Base case
if N == 1
    X = x;
    return;
end

% Split into even and odd indexed samples
evenSamples = x(1:2:end);
oddSamples = x(2:2:end);

% Recursive Fourier transforms
E = fft_recursive(evenSamples);
O = fft_recursive(oddSamples);

halfN = N/2;

% Allocate complex output
X = complex(zeros(1, N));

% Butterfly operations
for k = 0:halfN-1

    theta = 2*pi*k/N;

    W = cos(theta) - 1i*sin(theta);

    T = W * O(k+1);

    X(k+1) = E(k+1) + T;

    X(k+halfN+1) = E(k+1) - T;

end

end
