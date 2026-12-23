
function [value, ssimMap] = custom_ssim(I, R, dataRange)
% CUSTOM_SSIM
% Gaussian-window structural similarity.

if nargin < 3
    dataRange = 1;
end

if isempty(I) || ...
        ~isequal(size(I), size(R))

    error('Image size mismatch.');
end

I = double(I);
R = double(R);

validateattributes(dataRange, ...
    {'numeric'}, ...
    {'scalar', 'real', ...
    'positive', 'finite'});

if ~isreal(I) || ~isreal(R) || ...
        ndims(I) > 3 || ...
        any(~isfinite(I(:))) || ...
        any(~isfinite(R(:)))

    error('Invalid image values.');
end

M = size(I,1);
N = size(I,2);
C = size(I,3);

% Maximum 11x11 window
windowSize = min([11 M N]);

if mod(windowSize,2) == 0
    windowSize = windowSize - 1;
end

radius = floor(windowSize/2);
sigma = 1.5;

% The isotropic Gaussian factors into two normalized 1-D kernels.
offset = -radius:radius;
kernel = exp(-(offset.^2)/(2*sigma^2));
kernel = kernel/sum(kernel);

C1 = (0.01*dataRange)^2;
C2 = (0.03*dataRange)^2;

mapH = M-windowSize+1;
mapW = N-windowSize+1;

ssimMap = zeros(mapH,mapW,C);

for c = 1:C

    A = I(:,:,c);
    B = R(:,:,c);

    % Local means
    muA = conv2(kernel,kernel,A,'valid');
    muB = conv2(kernel,kernel,B,'valid');

    % Second moments
    secondA = conv2(kernel,kernel,A.^2,'valid');
    secondB = conv2(kernel,kernel,B.^2,'valid');
    crossAB = conv2(kernel,kernel,A.*B,'valid');

    % Variances and covariance
    varA = max(secondA-muA.^2,0);
    varB = max(secondB-muB.^2,0);

    covAB = crossAB-muA.*muB;

    numerator = ...
        (2*muA.*muB+C1) .* ...
        (2*covAB+C2);

    denominator = ...
        (muA.^2+muB.^2+C1) .* ...
        (varA+varB+C2);

    ssimMap(:,:,c) = ...
        numerator./denominator;

end

value = mean(ssimMap(:));

end
