
function info = inspect_frequency(Fs, row, col, channel)
    % INSPECT_FREQUENCY
    % Analyzes a selected coefficient of a
    % centered Fourier spectrum.
    %
    % row and col use MATLAB indexing.

    if nargin < 4
        channel = 1;
    end

    [M, N, C] = size(Fs);

    if row < 1 || row > M || ...
       col < 1 || col > N || ...
       channel < 1 || channel > C || ...
       row ~= floor(row) || ...
       col ~= floor(col) || ...
       channel ~= floor(channel)

        error('Invalid frequency coordinates.');

    end

    centerRow = floor(M/2) + 1;
    centerCol = floor(N/2) + 1;

    % Centered frequency indices
    u = col - centerCol;
    v = row - centerRow;

    % Normalized spatial frequencies
    fx = u/N;
    fy = v/M;

    radialFrequency = sqrt(fx^2 + fy^2);

    coefficient = Fs(row, col, channel);

    magnitudeValue = abs(coefficient);

    % Find the conjugate coordinate
    symmetricRow = mod( ...
        -v + floor(M/2), M) + 1;

    symmetricCol = mod( ...
        -u + floor(N/2), N) + 1;

    % DC and self-conjugate Nyquist bins
    isSelfConjugate = ...
        row == symmetricRow && ...
        col == symmetricCol;

    if isSelfConjugate

        amplitude = magnitudeValue/(M*N);

    else

        amplitude = 2*magnitudeValue/(M*N);

    end

    % Phase
    if magnitudeValue < 1e-10
        phaseDegrees = NaN;
    else
        phaseDegrees = angle(coefficient)*180/pi;
    end

    % Period and orientation
    if radialFrequency == 0

        period = Inf;
        frequencyAngle = NaN;
        stripeAngle = NaN;

    else

        period = 1/radialFrequency;

        frequencyAngle = ...
            atan2(fy, fx)*180/pi;

        stripeAngle = ...
            mod(frequencyAngle + 90, 180);

    end

    % Return structured results
    info.Row = row;
    info.Column = col;
    info.Channel = channel;

    info.U = u;
    info.V = v;

    info.FrequencyX = fx;
    info.FrequencyY = fy;
    info.RadialFrequency = radialFrequency;

    info.Coefficient = coefficient;
    info.Magnitude = magnitudeValue;
    info.Amplitude = amplitude;
    info.PhaseDegrees = phaseDegrees;

    info.PeriodPixels = period;
    info.FrequencyAngle = frequencyAngle;
    info.StripeAngle = stripeAngle;

    info.SymmetricRow = symmetricRow;
    info.SymmetricColumn = symmetricCol;

end
