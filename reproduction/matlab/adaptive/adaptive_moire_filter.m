
function [R,details] = ...
    adaptive_moire_filter(G,params,method,Fs,sweepIndex)

    % ADAPTIVE_MOIRE_FILTER
    % Blind adaptive frequency-domain restoration.
    %
    % Input: corrupted grayscale or RGB image.
    % Output: restored image and analysis details.

    if nargin < 2
        params = adaptive_default_params();
    end

    if nargin < 3, method = 'iterative'; end
    if nargin < 4, Fs = []; end
    if nargin < 5, sweepIndex = []; end
    optimized = strcmp(method,'vectorized');
    backgroundFunction = @estimate_spectral_background;
    if optimized, backgroundFunction = @estimate_spectral_background_optimized; end

    validateattributes(G,{'numeric'}, ...
        {'real','finite','nonempty'});

    G = double(G);

    if ndims(G) > 3 || ...
       any(G(:)<0) || any(G(:)>1)

        error('Invalid normalized image.');
    end

    C = size(G,3);

    if C ~= 1 && C ~= 3
        error('Expected grayscale or RGB image.');
    end

    totalTimer = tic;

    % ==============================
    % 1. Fourier analysis
    % ==============================

    timer = tic;

    if isempty(Fs)
        Fs = custom_fftshift2(custom_image_fft(G,method));
    end

    fourierTime = toc(timer);

    M = size(Fs,1);
    N = size(Fs,2);

    H = ones(M,N,C);

    channelPeaks = cell(C,1);
    channelAnalysis = cell(C,1);

    % ==============================
    % 2. Adaptive detection
    % ==============================

    timer = tic;

    for c = 1:C

        if ~isempty(sweepIndex)
            backgroundFunction = @(L,w) memoized_sweep_background(L,w,3*(sweepIndex-1)+c);
        end

        [peaks,analysis] = ...
            detect_moire_peaks( ...
            Fs(:,:,c),params,backgroundFunction);

        channelPeaks{c} = peaks;

        channelAnalysis{c} = analysis;

        H(:,:,c) = ...
            create_adaptive_notch_mask( ...
            M,N,peaks,params);

    end

    detectionTime = toc(timer);

    % ==============================
    % 3. Apply adaptive mask
    % ==============================

    timer = tic;

    if optimized && all(H(:)==1)
        R = G;
        filterDetails = struct('FilteredSpectrum',Fs,'ImaginaryResidual',0, ...
            'ClippingRatio',0,'ReconstructionTime',0);
    elseif optimized
        [R,filterDetails] = apply_filter_to_spectrum(Fs,H,size(G),method);
    else
        [R,filterDetails] = apply_frequency_filter(G,H);
    end

    filteringTime = toc(timer);

    % ==============================
    % 4. Store results
    % ==============================

    details.Peaks = channelPeaks;
    details.Analysis = channelAnalysis;

    details.Mask = H;

    details.OriginalSpectrum = Fs;

    details.FilteredSpectrum = ...
        filterDetails.FilteredSpectrum;

    details.ImaginaryResidual = ...
        filterDetails.ImaginaryResidual;

    details.ClippingRatio = ...
        filterDetails.ClippingRatio;

    details.PeakCount = ...
        cellfun(@numel,channelPeaks);

    details.FourierTime = fourierTime;

    details.DetectionTime = detectionTime;

    details.FilteringTime = filteringTime;

    details.ReconstructionTime = filterDetails.ReconstructionTime;

    details.ExecutionTime = toc(totalTimer);

    details.Parameters = params;

end
