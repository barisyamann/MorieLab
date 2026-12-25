
function H = create_frequency_filter( ...
    M, N, filterType, family, params)

    % CREATE_FREQUENCY_FILTER
    % Creates centered 2D frequency masks.
    % All frequency parameters: cycles/pixel.

    if nargin < 5
        params = struct();
    end

    if ~isfield(params, 'order')
        params.order = 2;
    end

    order = params.order;

    [~, ~, FX, FY, D] = ...
        custom_frequency_grid(M, N);

    switch lower(filterType)

        case 'lowpass'

            H = lowpass_response( ...
                D, params.cutoff, family, order);

        case 'highpass'

            H = 1 - lowpass_response( ...
                D, params.cutoff, family, order);

        case {'bandpass', 'bandstop'}

            low = params.lowCutoff;
            high = params.highCutoff;

            validateattributes(low, {'numeric'}, ...
                {'scalar', 'real', ...
                 'finite', 'positive'});

            validateattributes(high, {'numeric'}, ...
                {'scalar', 'real', ...
                 'finite', 'positive'});

            if low >= high
                error('Invalid frequency band.');
            end

            HP = 1 - lowpass_response( ...
                D, low, family, order);

            LP = lowpass_response( ...
                D, high, family, order);

            BP = HP .* LP;

            if strcmpi(filterType, 'bandpass')
                H = BP;
            else
                H = 1 - BP;
            end

        case 'notchreject'

            centers = params.centers;
            radius = params.radius;

            validateattributes(centers, ...
                {'numeric'}, ...
                {'real', 'finite', '2d'});

            if size(centers, 2) ~= 2
                error('Centers must be K-by-2.');
            end

            if any(abs(centers(:)) > 0.5)
                error('Invalid frequency centers.');
            end

            validateattributes(radius, ...
                {'numeric'}, ...
                {'real', 'finite', ...
                 'positive', 'vector'});

            K = size(centers, 1);

            if isscalar(radius)
                radius = repmat(radius, K, 1);
            end

            if numel(radius) ~= K
                error('Invalid radius count.');
            end

            H = ones(M, N);

            for k = 1:K

                fx0 = centers(k, 1);
                fy0 = centers(k, 2);

                r = radius(k);

                % Circular frequency distances
                dxPlus = mod( ...
                    FX - fx0 + 0.5, 1) - 0.5;

                dyPlus = mod( ...
                    FY - fy0 + 0.5, 1) - 0.5;

                dxMinus = mod( ...
                    FX + fx0 + 0.5, 1) - 0.5;

                dyMinus = mod( ...
                    FY + fy0 + 0.5, 1) - 0.5;

                Dplus = sqrt( ...
                    dxPlus.^2 + dyPlus.^2);

                Dminus = sqrt( ...
                    dxMinus.^2 + dyMinus.^2);

                HPplus = 1 - lowpass_response( ...
                    Dplus, r, family, order);

                HPminus = 1 - lowpass_response( ...
                    Dminus, r, family, order);

                % Self-conjugate frequency check
                dx = mod(2*fx0 + 0.5, 1) - 0.5;
                dy = mod(2*fy0 + 0.5, 1) - 0.5;

                if abs(dx) < 1e-12 && ...
                   abs(dy) < 1e-12

                    H = H .* HPplus;

                else

                    H = H .* HPplus .* HPminus;

                end
            end

            % Optional mean preservation
            if isfield(params, 'preserveDC') && ...
               params.preserveDC

                H(floor(M/2)+1, ...
                  floor(N/2)+1) = 1;
            end

        otherwise

            error('Unknown filter type.');

    end

    % Keep valid gain range
    H = min(max(H, 0), 1);

end
