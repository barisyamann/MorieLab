
function value = custom_psnr(I, R, dataRange)
% CUSTOM_PSNR
% Peak signal-to-noise ratio.

if nargin < 3
    dataRange = 1;
end

validateattributes(dataRange, ...
    {'numeric'}, ...
    {'scalar', 'real', ...
    'positive', 'finite'});

mseValue = custom_mse(I, R);

if mseValue == 0

    value = Inf;

else

    value = 10*log10( ...
        dataRange^2/mseValue);

end

end
