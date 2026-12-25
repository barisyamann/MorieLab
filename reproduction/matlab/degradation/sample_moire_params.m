
function p = sample_moire_params(mode)
% SAMPLE_MOIRE_PARAMS
% Generates randomized Moire parameters.

p = struct();

switch lower(mode)

    case 'single'
        K = 1;

    case 'multi'
        K = randi([2 4]);

    case 'spatial'
        K = 1;

    case 'color'
        K = 3;

    case 'multiplicative'
        K = 1;

    otherwise
        error('Unknown Moire model.');

end

% Random orientations
theta = 2*pi*rand(1, K);

% Number of cycles across the image
radialBins = randi([4 28], 1, K);

% Integer frequency bins
p.u = round(radialBins .* cos(theta));
p.v = round(radialBins .* sin(theta));

% Random phases
p.phase = 2*pi*rand(1, K);

% Random amplitudes
p.A = 0.04 + 0.12*rand(1, K);

% Default chirp parameters
p.chirpX = 0;
p.chirpY = 0;

switch lower(mode)

    case 'multi'

        p.A = p.A/K;

    case 'spatial'

        p.chirpX = 3 + 9*rand;
        p.chirpY = 2 + 6*rand;

    case 'multiplicative'

        p.A = 0.10 + 0.25*rand;

end

end
