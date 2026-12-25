
function [G, pattern, meta] = generate_moire(I, mode, p)
    % GENERATE_MOIRE
    % Generates five synthetic Moire models.

    if nargin < 2
        mode = 'single';
    end

    if nargin < 3 || isempty(p)
        p = sample_moire_params(mode);
    end

    mode = lower(mode);

    I = double(I);

    if isempty(I) || ~isreal(I) || ndims(I) > 3 || ...
       any(~isfinite(I(:))) || ...
       any(I(:) < 0) || any(I(:) > 1)

        error('Input must be a normalized real image.');

    end

    H = size(I, 1);
    W = size(I, 2);
    C = size(I, 3);

    if C ~= 1 && C ~= 3
        error('Only grayscale and RGB are supported.');
    end

    % Normalized spatial coordinates
    [X, Y] = meshgrid( ...
        (0:W-1)/W, ...
        (0:H-1)/H);

    pattern = zeros(size(I));

    switch mode

        % MODEL 1: Single Frequency
        case 'single'

            phase = 2*pi*( ...
                p.u(1)*X + ...
                p.v(1)*Y) + p.phase(1);

            M = p.A(1)*cos(phase);

            pattern = repmat(M, [1 1 C]);

            degraded = I + pattern;

        % MODEL 2: Multiple Frequencies
        case 'multi'

            M = zeros(H, W);

            K = numel(p.A);

            for k = 1:K

                phase = 2*pi*( ...
                    p.u(k)*X + ...
                    p.v(k)*Y) + p.phase(k);

                M = M + p.A(k)*cos(phase);

            end

            pattern = repmat(M, [1 1 C]);

            degraded = I + pattern;

        % MODEL 3: Spatially Varying
        case 'spatial'

            envelope = 0.65 + ...
                0.35*cos(2*pi*X);

            A = p.A(1)*envelope;

            phase = 2*pi*( ...
                p.u(1)*X + ...
                p.v(1)*Y + ...
                p.chirpX*X.^2 + ...
                p.chirpY*Y.^2) ...
                + p.phase(1);

            M = A .* cos(phase);

            pattern = repmat(M, [1 1 C]);

            degraded = I + pattern;

        % MODEL 4: Color Moire
        case 'color'

            if C ~= 3
                error('Color Moire requires an RGB image.');
            end

            for c = 1:3

                phase = 2*pi*( ...
                    p.u(c)*X + ...
                    p.v(c)*Y) + p.phase(c);

                pattern(:,:,c) = ...
                    p.A(c)*cos(phase);

            end

            degraded = I + pattern;

        % MODEL 5: Multiplicative
        case 'multiplicative'

            phase = 2*pi*( ...
                p.u(1)*X + ...
                p.v(1)*Y) + p.phase(1);

            M = p.A(1)*cos(phase);

            pattern = repmat(M, [1 1 C]);

            degraded = I .* (1 + pattern);

        otherwise

            error('Unknown Moire model.');

    end

    % Measure clipping
    clipped = degraded < 0 | degraded > 1;

    clippingRatio = nnz(clipped)/numel(degraded);

    % Restrict pixel values to [0,1]
    G = min(max(degraded, 0), 1);

    % Metadata
    meta.Mode = mode;
    meta.Parameters = p;
    meta.ImageSize = size(I);
    meta.ClippingRatio = clippingRatio;
    meta.MSE = custom_mse(I, G);

    meta.EffectiveNoiseMSE = ...
        mean(abs(G(:)-I(:)).^2);

end
