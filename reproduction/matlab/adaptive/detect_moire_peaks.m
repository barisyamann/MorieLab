
function [peaks, analysis] = ...
    detect_moire_peaks(Fs, params, backgroundFunction)

    % DETECT_MOIRE_PEAKS
    % Detects suspicious periodic components
    % from a centered 2D Fourier spectrum.
    %
    % No clean image or degradation metadata.

    if nargin < 2
        params = adaptive_default_params();
    end

    if nargin < 3, backgroundFunction = @estimate_spectral_background; end

    validateattributes(Fs, {'numeric'}, ...
        {'2d','finite','nonempty'});

    M = size(Fs,1);
    N = size(Fs,2);

    centerRow = floor(M/2)+1;
    centerCol = floor(N/2)+1;

    % ==============================
    % 1. Log magnitude
    % ==============================

    A = custom_magnitude(Fs);

    L = log(1+A);

    % ==============================
    % 2. Spectral background
    % ==============================

    windowSize = min([ ...
        params.backgroundWindow M N]);

    if mod(windowSize,2) == 0
        windowSize = windowSize-1;
    end

    B = backgroundFunction( ...
        L,windowSize);

    % ==============================
    % 3. Spectral residual
    % ==============================

    residual = L-B;

    [~,~,FX,FY,D] = ...
        custom_frequency_grid(M,N);

    % Exclude protected low frequencies
    valid = D >= params.minFrequency;

    valid(centerRow,centerCol) = false;

    values = residual(valid);

    % ==============================
    % 4. Adaptive threshold
    % ==============================

    if isempty(values)

        med = 0;
        madValue = 0;
        robustSigma = 0;
        threshold = Inf;

    else

        med = median(values);

        madValue = median(abs(values-med));

        robustSigma = 1.4826*madValue;

        threshold = max( ...
            params.minResidual, ...
            med+params.alpha*robustSigma);

    end

    candidates = valid & ...
        residual > threshold;

    % ==============================
    % 5. Local maximum detection
    % ==============================

    localMax = true(M,N);

    for dy = -1:1

        for dx = -1:1

            if dx == 0 && dy == 0
                continue;
            end

            neighbor = circshift( ...
                residual,[dy dx]);

            localMax = localMax & ...
                residual >= neighbor;

        end

    end

    candidateMask = candidates & localMax;

    candidateIndices = find(candidateMask);

    [~,sortOrder] = sort( ...
        residual(candidateIndices),'descend');

    candidateIndices = ...
        candidateIndices(sortOrder);

    % ==============================
    % 6. Initialize peak structures
    % ==============================

    peaks = struct( ...
        'Row',{}, ...
        'Column',{}, ...
        'SymmetricRow',{}, ...
        'SymmetricColumn',{}, ...
        'FrequencyX',{}, ...
        'FrequencyY',{}, ...
        'Magnitude',{}, ...
        'BackgroundMagnitude',{}, ...
        'Residual',{}, ...
        'WidthBins',{}, ...
        'Width',{}, ...
        'Strength',{});

    % Suppression map avoids selecting
    % the same peak or its conjugate twice.

    suppressed = false(M,N);

    % ==============================
    % 7. Select peak pairs
    % ==============================

    for k = 1:numel(candidateIndices)

        if numel(peaks) >= params.maxPeaks
            break;
        end

        [row,col] = ind2sub( ...
            [M N],candidateIndices(k));

        if suppressed(row,col)
            continue;
        end

        u = col-centerCol;
        v = row-centerRow;

        symmetricRow = ...
            mod(-v+floor(M/2),M)+1;

        symmetricCol = ...
            mod(-u+floor(N/2),N)+1;

        if suppressed(symmetricRow,symmetricCol)
            continue;
        end

        % Both members must pass the
        % residual threshold.
        if ~candidates(symmetricRow,symmetricCol)
            continue;
        end

        % ==========================
        % 8. Adaptive width
        % ==========================

        width1 = estimate_width( ...
            residual,row,col,params);

        width2 = estimate_width( ...
            residual,symmetricRow, ...
            symmetricCol,params);

        widthBins = (width1+width2)/2;

        width = widthBins/min(M,N);

        % ==========================
        % 9. Adaptive strength
        % ==========================

        peakMagnitude = ...
            (A(row,col)+ ...
            A(symmetricRow,symmetricCol))/2;

        backgroundMagnitude = ...
            (expm1(B(row,col))+ ...
            expm1(B(symmetricRow, ...
            symmetricCol)))/2;

        strength = 1- ...
            backgroundMagnitude/ ...
            max(peakMagnitude,eps);

        strength = min(max(strength,0), ...
            params.maxStrength);

        % Save peak
        p.Row = row;
        p.Column = col;

        p.SymmetricRow = symmetricRow;
        p.SymmetricColumn = symmetricCol;

        p.FrequencyX = FX(row,col);
        p.FrequencyY = FY(row,col);

        p.Magnitude = peakMagnitude;

        p.BackgroundMagnitude = ...
            backgroundMagnitude;

        p.Residual = residual(row,col);

        p.WidthBins = widthBins;
        p.Width = width;

        p.Strength = strength;

        peaks(end+1) = p;

        % ==========================
        % 10. Non-maximum suppression
        % ==========================

        suppressed = suppress_nearby( ...
            suppressed,row,col, ...
            params.minPeakDistanceBins);

        suppressed = suppress_nearby( ...
            suppressed,symmetricRow, ...
            symmetricCol, ...
            params.minPeakDistanceBins);

    end

    % Analysis outputs
    analysis.LogMagnitude = L;
    analysis.Background = B;
    analysis.Residual = residual;

    analysis.Median = med;
    analysis.MAD = madValue;

    analysis.RobustSigma = robustSigma;
    analysis.Threshold = threshold;

    analysis.CandidateMask = candidateMask;

end


function width = estimate_width(R,row,col,params)
    % Estimates peak extent using ring averages.

    M = size(R,1);
    N = size(R,2);

    peakValue = R(row,col);

    limit = params.widthFraction*peakValue;

    maxRadius = min( ...
        floor(params.maxWidthBins), ...
        floor((min(M,N)-1)/2));

    width = params.minWidthBins;

    if maxRadius < 1
        return;
    end

    for r = 1:maxRadius

        [DX,DY] = meshgrid(-r:r,-r:r);

        distance = hypot(DX,DY);

        ring = distance > r-1 & ...
               distance <= r;

        rows = mod( ...
            row-1+DY(ring),M)+1;

        cols = mod( ...
            col-1+DX(ring),N)+1;

        indices = sub2ind( ...
            [M N],rows,cols);

        ringValues = max(R(indices),0);

        ringMean = mean(ringValues);

        width = max( ...
            params.minWidthBins,r);

        if ringMean <= limit
            break;
        end

    end

    width = min(width,params.maxWidthBins);

end


function suppressed = ...
    suppress_nearby(suppressed,row,col,radius)

    M = size(suppressed,1);
    N = size(suppressed,2);

    [X,Y] = meshgrid(1:N,1:M);

    dx = abs(X-col);
    dy = abs(Y-row);

    dx = min(dx,N-dx);
    dy = min(dy,M-dy);

    distance = hypot(dx,dy);

    suppressed = suppressed | ...
        distance <= radius;

end
