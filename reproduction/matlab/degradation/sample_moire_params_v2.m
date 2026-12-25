
function p = sample_moire_params_v2(mode,severity)
    % SAMPLE_MOIRE_PARAMS_V2
    % Generates parameters for eight synthetic
    % Moire degradation models.

    if nargin < 1
        mode = 'single';
    end

    if nargin < 2
        severity = 'moderate';
    end

    mode = lower(char(mode));
    severity = lower(char(severity));

    % ==============================
    % 1. Severity intervals
    % ==============================

    switch severity

        case 'mild'
            amplitudeRange = [0.02 0.05];

        case 'moderate'
            amplitudeRange = [0.06 0.12];

        case 'severe'
            amplitudeRange = [0.14 0.22];

        otherwise
            error('Unknown severity level.');

    end

    % ==============================
    % 2. Number of components
    % ==============================

    switch mode

        case 'multi'
            K = randi([2 4]);

        case 'color'
            K = 3;

        case {'single','spatial', ...
              'multiplicative','offbin', ...
              'localized','curved'}

            K = 1;

        otherwise
            error('Unknown Moire model.');

    end

    % ==============================
    % 3. Frequency parameters
    % ==============================

    theta = 2*pi*rand(1,K);

    radialBins = randi([4 28],1,K);

    p.u = round(radialBins.*cos(theta));
    p.v = round(radialBins.*sin(theta));

    % Avoid duplicate conjugate pairs
    for k = 2:K

        duplicate = true;

        while duplicate

            direct = ...
                p.u(1:k-1) == p.u(k) & ...
                p.v(1:k-1) == p.v(k);

            conjugate = ...
                p.u(1:k-1) == -p.u(k) & ...
                p.v(1:k-1) == -p.v(k);

            duplicate = any(direct | conjugate);

            if duplicate

                t = 2*pi*rand;
                r = randi([4 28]);

                p.u(k) = round(r*cos(t));
                p.v(k) = round(r*sin(t));

            end

        end

    end

    p.phase = 2*pi*rand(1,K);

    % ==============================
    % 4. Amplitude
    % ==============================

    aMin = amplitudeRange(1);
    aMax = amplitudeRange(2);

    p.A = aMin+(aMax-aMin)*rand(1,K);

    if strcmp(mode,'multi')

        % Limit total amplitude budget
        p.A = p.A/K;

    end

    % ==============================
    % 5. Additional parameters
    % ==============================

    p.chirpX = 0;
    p.chirpY = 0;

    p.centerX = 0.5;
    p.centerY = 0.5;

    p.sigmaX = 0.15;
    p.sigmaY = 0.15;

    p.curvature = 0;
    p.curveFrequency = 1;

    p.offsetX = 0;
    p.offsetY = 0;

    switch mode

        case 'spatial'

            p.chirpX = 3+9*rand;
            p.chirpY = 2+6*rand;

        case 'offbin'

            p.offsetX = ...
                (0.15+0.30*rand) ...
                *random_sign();

            p.offsetY = ...
                (0.15+0.30*rand) ...
                *random_sign();

            p.u = p.u+p.offsetX;
            p.v = p.v+p.offsetY;

        case 'localized'

            p.centerX = 0.2+0.6*rand;
            p.centerY = 0.2+0.6*rand;

            p.sigmaX = 0.08+0.17*rand;
            p.sigmaY = 0.08+0.17*rand;

        case 'curved'

            p.curvature = 0.4+1.4*rand;
            p.curveFrequency = randi([1 2]);

    end

    p.Mode = mode;
    p.Severity = severity;

end


function s = random_sign()

    if rand < 0.5
        s = -1;
    else
        s = 1;
    end

end
