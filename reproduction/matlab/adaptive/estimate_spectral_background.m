
function B = estimate_spectral_background(L, windowSize)
% ESTIMATE_SPECTRAL_BACKGROUND
% Circular local median estimation.

if nargin < 2
    windowSize = 7;
end

validateattributes(L, {'numeric'}, ...
    {'2d','real','finite','nonempty'});

validateattributes(windowSize, ...
    {'numeric'}, ...
    {'scalar','integer','positive','odd'});

L = double(L);

M = size(L,1);
N = size(L,2);

if windowSize > min(M,N)
    error('Background window is too large.');
end

radius = floor(windowSize/2);

neighborhoods = zeros( ...
    M,N,windowSize^2);

index = 0;

for dy = -radius:radius

    for dx = -radius:radius

        index = index+1;

        neighborhoods(:,:,index) = ...
            circshift(L,[dy dx]);

    end

end

B = median(neighborhoods,3);

end
