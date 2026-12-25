
function indices = custom_bit_reverse(N)
% CUSTOM_BIT_REVERSE
% Generates zero-based bit-reversed indices.

if ~isscalar(N) || ~isreal(N) || ...
        ~isfinite(N) || N < 1 || N ~= floor(N)
    error('N must be a positive integer.');
end

if 2^nextpow2(N) ~= N
    error('N must be a power of two.');
end

numberOfBits = log2(N);

indices = zeros(1, N);

for i = 0:N-1

    value = i;
    reversed = 0;

    for b = 1:numberOfBits

        % Extract least significant bit
        bit = mod(value, 2);

        % Append bit to reversed number
        reversed = 2*reversed + bit;

        % Remove least significant bit
        value = floor(value/2);

    end

    indices(i+1) = reversed;

end

end
