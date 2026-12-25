
function H = lowpass_response(D, cutoff, family, order)
% LOWPASS_RESPONSE
% Evaluates classical low-pass responses.

if nargin < 4
    order = 2;
end

validateattributes(D, {'numeric'}, ...
    {'real', 'finite', 'nonnegative'});

validateattributes(cutoff, {'numeric'}, ...
    {'scalar', 'real', 'finite', 'positive'});

validateattributes(order, {'numeric'}, ...
    {'scalar', 'integer', 'positive'});

D = double(D);

switch lower(family)

    case 'ideal'

        H = double(D <= cutoff);

    case 'gaussian'

        H = exp(-(D.^2)/(2*cutoff^2));

    case 'butterworth'

        H = 1./(1 + ...
            (D./cutoff).^(2*order));

    otherwise

        error('Unknown filter family.');

end
end
