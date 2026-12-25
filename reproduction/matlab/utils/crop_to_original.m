
function I = crop_to_original(padded, originalSize)
% CROP_TO_ORIGINAL
% Removes bottom and right padding.

if numel(originalSize) < 2
    error('Invalid original size.');
end

M = originalSize(1);
N = originalSize(2);

if M < 1 || N < 1 || ...
        M ~= floor(M) || N ~= floor(N) || ...
        M > size(padded, 1) || ...
        N > size(padded, 2)

    error('Invalid crop dimensions.');
end

I = padded(1:M, 1:N, :);

end
