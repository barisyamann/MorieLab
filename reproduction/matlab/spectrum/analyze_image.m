
function analysis = analyze_image(I, method)
% ANALYZE_IMAGE
% Performs complete Fourier analysis.

if nargin < 2
    method = 'iterative';
end

if isempty(I) || ~isnumeric(I)
    error('Invalid image.');
end

I = double(I);

if any(~isfinite(I(:))) || ...
        any(I(:) < 0) || any(I(:) > 1)

    error('Image must be normalized to [0, 1].');

end

% Forward transform
timer = tic;

[F, originalSize] = ...
    custom_image_fft(I, method);

forwardTime = toc(timer);

% Center the spectrum
Fs = custom_fftshift2(F);

% Spectral components
A = custom_magnitude(Fs);
P = custom_phase(Fs);
L = custom_log_magnitude(Fs);

% Frequency coordinates
M = size(Fs, 1);
N = size(Fs, 2);

[U, V, FX, FY, D] = ...
    custom_frequency_grid(M, N);

% Inverse transform
timer = tic;

R = custom_image_ifft( ...
    custom_ifftshift2(Fs), ...
    originalSize, method);

inverseTime = toc(timer);

% Error analysis
mseValue = custom_mse(I, R);

maxError = custom_max_error(I, R);

imaginaryResidual = max(abs(imag(R(:))));

% Store analysis data
analysis.Image = I;

analysis.OriginalSize = originalSize;
analysis.PaddedSize = size(F);

analysis.Spectrum = F;
analysis.ShiftedSpectrum = Fs;

analysis.Magnitude = A;
analysis.Phase = P;
analysis.LogMagnitude = L;

analysis.U = U;
analysis.V = V;

analysis.FrequencyX = FX;
analysis.FrequencyY = FY;
analysis.RadialFrequency = D;

analysis.Reconstructed = R;
analysis.ErrorMap = abs(I - R);

analysis.MSE = mseValue;
analysis.MaxError = maxError;

analysis.ImaginaryResidual = ...
    imaginaryResidual;

analysis.ForwardTime = forwardTime;
analysis.InverseTime = inverseTime;

end
