
function demo_phase_magnitude(I)
% DEMO_PHASE_MAGNITUDE
% Demonstrates the effects of phase
% and magnitude on image reconstruction.

I = custom_rgb2gray(I);

[F, originalSize] = custom_image_fft(I);

A = abs(F);

% Original reconstruction
R_original = custom_image_ifft( ...
    F, originalSize);

% Magnitude-only reconstruction
F_magnitude = A;

R_magnitude = custom_image_ifft( ...
    F_magnitude, originalSize);

% Phase-only reconstruction
F_phase = complex(zeros(size(F)));

tolerance = max(A(:))*1e-12;

valid = A > tolerance;

F_phase(valid) = F(valid)./A(valid);

R_phase = custom_image_ifft( ...
    F_phase, originalSize);

% Visualization
figure( ...
    'Name', 'Magnitude and Phase Experiment', ...
    'Color', 'white');

tiledlayout(2,2);

nexttile;
imshow(I);
title('Input Image');

nexttile;
imshow(min(max(real(R_original), 0), 1));
title('Original Reconstruction');

ax = nexttile;
imagesc(real(R_magnitude));
axis image off;
colormap(ax, gray(256));
colorbar;
title('Magnitude Only');

ax = nexttile;
imagesc(real(R_phase));
axis image off;
colormap(ax, gray(256));
colorbar;
title('Phase Only');

sgtitle('Importance of Fourier Phase');

end
