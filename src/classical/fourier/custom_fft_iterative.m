
function X = custom_fft_iterative(x)
% CUSTOM_FFT_ITERATIVE
% Iterative radix-2 decimation-in-time FFT.
%
% Complexity: O(N log2(N))

if isempty(x) || ~isvector(x)
    error('Input must be a non-empty vector.');
end

isColumn = iscolumn(x);

x = double(x(:).');

N = length(x);

if 2^nextpow2(N) ~= N
    error('custom_fft_iterative:InvalidLength', ...
        'Input length must be a power of two.');
end

% Stage 1: Bit reversal
indices = custom_bit_reverse(N);

X = complex(x(indices + 1));

% Stage 2: Butterfly calculations
numberOfStages = log2(N);

for stage = 1:numberOfStages

    blockSize = 2^stage;
    halfBlock = blockSize/2;

    for blockStart = 1:blockSize:N

        for k = 0:halfBlock-1

            theta = 2*pi*k/blockSize;

            W = cos(theta) - 1i*sin(theta);

            evenIndex = blockStart + k;
            oddIndex = evenIndex + halfBlock;

            E = X(evenIndex);
            T = W * X(oddIndex);

            X(evenIndex) = E + T;
            X(oddIndex) = E - T;

        end

    end

end

if isColumn
    X = X.';
end

end
