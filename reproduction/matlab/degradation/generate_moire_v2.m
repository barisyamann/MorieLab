
function [G,pattern,meta] = ...
    generate_moire_v2(I,mode,p)

    % GENERATE_MOIRE_V2
    % Supports eight synthetic degradation models.

    if nargin < 2
        mode = 'single';
    end

    if nargin < 3
        p = sample_moire_params_v2( ...
            mode,'moderate');
    end

    mode = lower(char(mode));

    validateattributes(I,{'numeric'}, ...
        {'real','finite','nonempty'});

    I = double(I);

    if ndims(I)>3 || ...
       any(I(:)<0) || any(I(:)>1)

        error('Invalid normalized image.');
    end

    M = size(I,1);
    N = size(I,2);
    C = size(I,3);

    if C~=1 && C~=3
        error('Expected grayscale or RGB image.');
    end

    if min(M,N)<128
        error('Minimum image size is 128x128.');
    end

    if numel(p.u)~=numel(p.v) || ...
       numel(p.u)~=numel(p.A) || ...
       numel(p.u)~=numel(p.phase)

        error('Inconsistent component parameters.');
    end

    if any(abs(p.u)>=N/2) || ...
       any(abs(p.v)>=M/2)

        error('Carrier frequencies exceed Nyquist.');
    end

    % ==============================
    % 1. Existing degradation models
    % ==============================

    existing = { ...
        'single','multi','spatial', ...
        'color','multiplicative'};

    if ismember(mode,existing)

        [G,pattern,meta] = ...
            generate_moire(I,mode,p);

    else

        % ==========================
        % 2. Normalized coordinates
        % ==========================

        [X,Y] = meshgrid( ...
            (0:N-1)/N, ...
            (0:M-1)/M);

        % ==========================
        % 3. New Moire models
        % ==========================

        switch mode

            case 'offbin'

                P = p.A(1)*cos( ...
                    2*pi*( ...
                    p.u(1)*X+ ...
                    p.v(1)*Y) ...
                    +p.phase(1));

            case 'localized'

                envelope = exp(-0.5*( ...
                    (X-p.centerX).^2/p.sigmaX^2 ...
                    +(Y-p.centerY).^2/p.sigmaY^2));

                carrier = cos( ...
                    2*pi*( ...
                    p.u(1)*X+ ...
                    p.v(1)*Y) ...
                    +p.phase(1));

                P = p.A(1)*envelope.*carrier;

            case 'curved'

                phase = 2*pi*( ...
                    p.u(1)*X+ ...
                    p.v(1)*Y+ ...
                    p.curvature*sin( ...
                    2*pi*p.curveFrequency*Y)) ...
                    +p.phase(1);

                P = p.A(1)*cos(phase);

            otherwise

                error('Unknown Moire model.');

        end

        pattern = repmat(P,[1 1 C]);

        degraded = I+pattern;

        clippingRatio = nnz( ...
            degraded<0 | degraded>1) ...
            /numel(degraded);

        G = min(max(degraded,0),1);

        meta.Mode = mode;
        meta.Parameters = p;
        meta.ImageSize = size(I);

        meta.ClippingRatio = clippingRatio;

    end

    % ==============================
    % 4. Common metadata
    % ==============================

    meta.MSE = custom_mse(I,G);
    meta.PSNR = custom_psnr(I,G);

    meta.EffectiveNoiseMSE = ...
        mean((G(:)-I(:)).^2);

    meta.PatternRMS = ...
        sqrt(mean(pattern(:).^2));

    meta.EffectiveNoiseRMS = ...
        sqrt(mean((G(:)-I(:)).^2));

    if isfield(p,'Severity')
        meta.Severity = p.Severity;
    else
        meta.Severity = 'custom';
    end

end
