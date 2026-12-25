function [R,details] = apply_filter_to_spectrum(Fs,H,originalSize,method,clipOutput)
% Apply a centered Hermitian mask and reconstruct an optionally unclipped image.
    if nargin < 4, method = 'vectorized'; end
    if nargin < 5, clipOutput = true; end
    timer = tic;
    if ~isnumeric(H) || ~isreal(H) || ...
       isempty(H) || ndims(H) > 3 || ...
       any(~isfinite(H(:))) || ...
       any(H(:) < 0) || any(H(:) > 1)

        error('Invalid frequency mask.');
    end

    M = size(Fs, 1);
    N = size(Fs, 2);
    C = size(Fs, 3);

    if size(H,1) ~= M || size(H,2) ~= N
        error('Mask size mismatch.');
    end

    maskChannels = size(H,3);

    if maskChannels ~= 1 && maskChannels ~= C
        error('Mask channel mismatch.');
    end

    filteredSpectrum = complex(zeros(size(Fs)));

    for c = 1:C

        if maskChannels == 1
            currentMask = H;
        else
            currentMask = H(:,:,c);
        end

        % Validate conjugate symmetry
        unshiftedMask = ...
            custom_ifftshift2(currentMask);

        rowMirror = mod(-(0:M-1), M) + 1;
        colMirror = mod(-(0:N-1), N) + 1;

        mirrored = unshiftedMask( ...
            rowMirror, colMirror);

        symmetryError = max(abs( ...
            unshiftedMask(:) - mirrored(:)));

        if symmetryError > 1e-10
            error('Frequency mask is not symmetric.');
        end

        % Frequency-domain multiplication
        filteredSpectrum(:,:,c) = ...
            Fs(:,:,c) .* currentMask;

    end

    % Inverse transform and crop
    F_unshifted = custom_ifftshift2( ...
        filteredSpectrum);

    reconstructionTimer = tic;
    raw = custom_image_ifft( ...
        F_unshifted, originalSize, method);

    imaginaryResidual = max(abs(imag(raw(:))));

    scale = max(1, max(abs(raw(:))));

    if imaginaryResidual > 1e-10*scale
        error('Unexpected imaginary residual.');
    end

    raw = real(raw);

    % Measure clipping
    clipped = raw < 0 | raw > 1;

    clippingRatio = nnz(clipped)/numel(raw);

    % Valid output image
    R = raw;
    if clipOutput, R = min(max(raw, 0), 1); end

    details.OriginalSpectrum = Fs;
    details.FilteredSpectrum = filteredSpectrum;
    details.Mask = H;
    details.RawReconstruction = raw;
    details.ImaginaryResidual = imaginaryResidual;
    details.ClippingRatio = clippingRatio;
    details.ReconstructionTime = toc(reconstructionTimer);
    details.ExecutionTime = toc(timer);

end
