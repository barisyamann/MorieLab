
function result = evaluate_restoration(I,G,R,tolerance,baseline)
    % EVALUATE_RESTORATION
    % Evaluates restoration quality against ground truth.
    %
    % I: Clean image
    % G: Corrupted image
    % R: Restored image

    if nargin < 4
        tolerance = 1e-3;
    end

    validateattributes(tolerance, ...
        {'numeric'}, ...
        {'scalar','real','finite','nonnegative'});

    if isempty(I) || ...
       ~isequal(size(I),size(G),size(R))

        error('Image size mismatch.');
    end

    % =====================================
    % 1. Basic quality metrics
    % =====================================

    if nargin < 5
        result.BeforeMSE = custom_mse(I,G);
        result.BeforePSNR = custom_psnr(I,G);
        result.BeforeSSIM = custom_ssim(I,G);
    else
        result.BeforeMSE = baseline.BeforeMSE;
        result.BeforePSNR = baseline.BeforePSNR;
        result.BeforeSSIM = baseline.BeforeSSIM;
    end
    if isequal(G,R)
        result.AfterMSE = result.BeforeMSE;
        result.AfterPSNR = result.BeforePSNR;
        result.AfterSSIM = result.BeforeSSIM;
    else
        result.AfterMSE = custom_mse(I,R);
        result.AfterPSNR = custom_psnr(I,R);
        result.AfterSSIM = custom_ssim(I,R);
    end

    % =====================================
    % 2. PSNR improvement
    % =====================================

    result.DeltaPSNR = psnr_change(result.BeforePSNR,result.AfterPSNR);

    result.DeltaSSIM = ...
        result.AfterSSIM-result.BeforeSSIM;

    % =====================================
    % 3. Relative MSE reduction
    % =====================================

    if result.BeforeMSE > 0

        result.MSEReduction = 100* ...
            (result.BeforeMSE-result.AfterMSE) ...
            /result.BeforeMSE;

    elseif result.AfterMSE == 0

        result.MSEReduction = 0;

    else

        result.MSEReduction = NaN;

    end

    % =====================================
    % 4. Restoration status
    % =====================================

    if result.DeltaPSNR > tolerance

        result.Status = "Improved";

    elseif result.DeltaPSNR < -tolerance

        result.Status = "Degraded";

    else

        result.Status = "Unchanged";

    end

    result.Improved = ...
        result.Status == "Improved";

    result.Unchanged = ...
        result.Status == "Unchanged";

    result.Degraded = ...
        result.Status == "Degraded";

end
