
function result = evaluate_peak_detection( ...
    detected,groundTruth,M,N,toleranceBins)

    % EVALUATE_PEAK_DETECTION
    % Evaluates conjugate frequency-pair detection.
    %
    % detected: K-by-2 normalized frequencies
    % groundTruth: L-by-2 normalized frequencies
    % M,N: Fourier spectrum dimensions

    if nargin < 5
        toleranceBins = 2;
    end

    if isempty(detected)
        detected = zeros(0,2);
    end

    if isempty(groundTruth)
        groundTruth = zeros(0,2);
    end

    validateattributes(detected, ...
        {'numeric'}, ...
        {'2d','real','finite','ncols',2});

    validateattributes(groundTruth, ...
        {'numeric'}, ...
        {'2d','real','finite','ncols',2});

    validateattributes(M,{'numeric'}, ...
        {'scalar','integer','positive'});

    validateattributes(N,{'numeric'}, ...
        {'scalar','integer','positive'});

    validateattributes(toleranceBins, ...
        {'numeric'}, ...
        {'scalar','real','finite','nonnegative'});

    K = size(detected,1);
    L = size(groundTruth,1);

    % Pairwise distances in FFT bins
    distances = Inf(K,L);

    for i = 1:K

        for j = 1:L

            % Direct frequency distance
            dx1 = detected(i,1)-groundTruth(j,1);
            dy1 = detected(i,2)-groundTruth(j,2);

            dx1 = mod(dx1+0.5,1)-0.5;
            dy1 = mod(dy1+0.5,1)-0.5;

            d1 = hypot(dx1*N,dy1*M);

            % Conjugate frequency distance
            dx2 = detected(i,1)+groundTruth(j,1);
            dy2 = detected(i,2)+groundTruth(j,2);

            dx2 = mod(dx2+0.5,1)-0.5;
            dy2 = mod(dy2+0.5,1)-0.5;

            d2 = hypot(dx2*N,dy2*M);

            distances(i,j) = min(d1,d2);

        end

    end

    % =====================================
    % Maximum-cardinality matching
    % =====================================

    owner = zeros(L,1);

    for i = 1:K

        visited = false(L,1);

        [~,owner,~] = augment_match( ...
            i,distances,toleranceBins, ...
            owner,visited);

    end

    matchedTruth = find(owner>0);

    matchedDetected = owner(matchedTruth);

    matchedDistances = zeros( ...
        numel(matchedTruth),1);

    for i = 1:numel(matchedTruth)

        matchedDistances(i) = distances( ...
            matchedDetected(i), ...
            matchedTruth(i));

    end

    TP = numel(matchedTruth);
    FP = K-TP;
    FN = L-TP;

    result.TruePositive = TP;
    result.FalsePositive = FP;
    result.FalseNegative = FN;

    if TP+FP > 0
        result.Precision = TP/(TP+FP);
    else
        result.Precision = NaN;
    end

    if TP+FN > 0
        result.Recall = TP/(TP+FN);
    else
        result.Recall = NaN;
    end

    if 2*TP+FP+FN > 0

        result.F1 = ...
            2*TP/(2*TP+FP+FN);

    else

        result.F1 = NaN;

    end

    if isempty(matchedDistances)

        result.MeanLocalizationError = NaN;
        result.MaxLocalizationError = NaN;

    else

        result.MeanLocalizationError = ...
            mean(matchedDistances);

        result.MaxLocalizationError = ...
            max(matchedDistances);

    end

    result.DetectedCount = K;
    result.GroundTruthCount = L;

    result.MatchedDetected = matchedDetected;
    result.MatchedGroundTruth = matchedTruth;

    result.MatchedDistances = matchedDistances;

end


function [success,owner,visited] = ...
    augment_match(i,distances,tolerance, ...
                  owner,visited)

    success = false;

    [~,order] = sort(distances(i,:));

    for j = order

        if distances(i,j) > tolerance
            continue;
        end

        if visited(j)
            continue;
        end

        visited(j) = true;

        if owner(j) == 0

            owner(j) = i;
            success = true;
            return;

        end

        [moved,owner,visited] = augment_match( ...
            owner(j),distances,tolerance, ...
            owner,visited);

        if moved

            owner(j) = i;
            success = true;
            return;

        end

    end

end
