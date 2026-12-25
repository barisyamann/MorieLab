# Mathematical model of classical restoration

## 1. Problem definition

The interaction of sampling grids can add periodic energy to an image. The moiré component ranges from globally stationary peaks to regional frequencies that vary across the image.

## 2. Mathematical model

Additive model G = I + n. The global approach applies a real, conjugate-symmetric mask to the centred spectrum of the observed image G. For multiplicative and clipped samples, the model is used at the level of the observed residual.

## 3. Equations used

| Component | Model |
|---|---|
| Fourier engine | Radix-2 butterflies E + W·O and E − W·O. W = exp(−2πik/b). |
| Radial background | The distance from the centre is rounded to an integer. Median, MAD, 1.4826·MAD and mean are computed inside each ring. |
| Multi-scale residual | At each scale R = log(1 + abs(F)) − median(log magnitude of the F neighbourhood). Z = (R − median(R)) / max(1.4826·MAD(R), 0.05). |
| Hann | w[n] = 0.5 − 0.5·cos(2πn/(N−1)). Applied as an outer product over both axes. |
| Fractional peak | δ = (L₋₁ − L₊₁) / (2·(L₋₁ − 2L₀ + L₊₁)). The curvature must be negative and abs(δ) ≤ 0.5. |
| Region axes | c = Σwᵢxᵢ / Σwᵢ. Σ = Σwᵢ(xᵢ−c)(xᵢ−c)ᵀ / Σwᵢ. The eigenvectors give the direction and the square roots of the eigenvalues give the width. |
| Elliptical notch | d² = (x′/σₓ)² + (y′/σᵧ)². Gaussian mask H = 1 − s·exp(−d²/2). Butterworth H = 1 − s/(1+d²ᵖ). |
| Overlapping synthesis | R(x) = Σ(wᵦ(x)·filteredBlockᵦ(x))/Σ(wᵦ(x)²). |
| Full-range BT.601 | Y = 0.299R + 0.587G + 0.114B, Cb = 0.5 + (B−Y)/1.772, Cr = 0.5 + (R−Y)/1.402. |
| Parallel fusion | R = W·R_local + (1−W)·R_global, W = C_local / max(C_local + C_global, eps). |

## 4. Algorithm steps

Compute the spectral log magnitude. Normalise it by the local and radial background estimate. Pair periodic maxima with their conjugates. Suppress nearby candidates. Compute the fractional position and, where needed, the region geometry. Apply the mask to the original spectrum. In the local method the block base is removed, added back before the synthesis window and normalised with squared Hann weights.

## 5. Pseudocode

~~~text
F = centered(customFFT(image))
A = robust_residual(F, config)
pairs = pair_and_suppress(A)
mask = symmetric_notches(pairs, region_geometry(A))
restored = customIFFT(unshift(F .* mask))
~~~

## 6. Input and output

The global input is an image and a configuration. The local input also takes a block size and an overlap ratio. The output is the restoration plus per-method spectrum, mask, confidence, peak, region and timing measurements.

## 7. Computational complexity

For P = M·N, the FFT is O(P(log M + log N)). The sorting upper bound of a median window of width w is O(P·w²·log(w²)). For K peaks the masks cost O(KP). The local cost is multiplied by the number of blocks.

## 8. Memory complexity

The FFT uses an O(P) spatial buffer. The plan cache keeps at most six lengths and plans of up to 8192 points. The median buffer is sliced into about 2¹⁸ neighbourhood samples. Local processing uses one block and full-size accumulation buffers.

## 9. Advantages

Conjugate symmetry keeps the synthesis real, DC protection keeps the mean spectral component, and periodic distance keeps the Nyquist neighbourhood. Multi-scale and local analysis adapt to different spectral geometries. A shared RGB score proposes candidates and each channel is suppressed according to its own residual support.

## 10. Limitations

Periodic natural textures can have similar spectral properties. Small blocks give higher spatial and lower frequency resolution. Small regions fall back to a circular width. Confidence scores are heuristic and normalised, not calibrated as probabilities.

## 11. Controlled numerical example

~~~matlab
setup
[x,y] = meshgrid(0:63);
G = 0.5+0.2*cos(2*pi*(8*x+6*y)/64);
[R,d] = restore_moire_image(G,restoration_default_config('v3'));
disp(custom_mse(0.5*ones(64),R))
disp(d.DetectedPeaks{1})
~~~

The expected conjugate frequencies are at (8/64, 6/64) and (−8/64, −6/64).

## 12. Relation to the MATLAB implementation

| Topic | Function |
|---|---|
| Custom FFT | custom_fft_plan, custom_fft_vectorized, custom_fft2 |
| Radial and multi-scale background | estimate_radial_background, estimate_multiscale_background |
| Peak and confidence | detect_moire_peaks_v2, refine_peak_subpixel, compute_peak_confidence |
| Directional/regional mask | detect_spectral_regions, create_elliptical_notch_mask |
| Local FFT and overlapping synthesis | pad_image_for_blocks, local_adaptive_moire_filter, reconstruct_overlap_add |
| Colour | custom_rgb2ycbcr, custom_ycbcr2rgb, fuse_channel_residuals |
| Global/local | fuse_global_local_results, hybrid_classical_moire_filter |

## 13. Unit test and benchmark results

Fractional peak, Hann leakage, orientation, FFT numerical agreement, RGB inverse transform and WOLA results are tested in test_classical_extensions.m. Controlled spectral measurements are in a separate run directory. The measured results are recorded in the [development status](../../DEVELOPMENT_STATUS.md).

### Usage examples per function

~~~matlab
% Reference error for a rectangular, complex image
X = reshape(sin(1:256) + 1i*cos(1:256),32,8);
F = custom_fft2(X,'vectorized');
max(abs(F-fft2(X)),[],'all')

% Radial and multi-scale residual
[L, params] = deal(log1p(abs(custom_fftshift2(custom_image_fft(G,'vectorized')))), ...
    advanced_moire_params());
valid = true(size(L));
[radial, rings] = estimate_radial_background(L);
[B, residual, score] = estimate_multiscale_background(L,valid,[3 7 15],'maximum');

% Same input for point, region and directional restoration
c = restoration_default_config('v3');
c.parameters.useHannWindow = true;
c.parameters.maskType = 'directional';
[Rdir, directional] = restore_moire_image(G,c);
c.parameters.maskType = 'region';
[Rregion, region] = restore_moire_image(G,c);

% Region-based restoration
c = restoration_default_config('v4');
c.blockSize = [32 64 128];
c.overlap = 0.5;
[Rlocal, local] = restore_moire_image(G,c);

% Invertible colour transform and shared RGB support
rgb = repmat(G,1,1,3);
roundTrip = custom_ycbcr2rgb(custom_rgb2ycbcr(rgb));
c = restoration_default_config('v5');
c.parameters.channelFusion = 'confidence';
c.fusionMode = 'parallel';
[Rhybrid, hybrid] = restore_moire_image(rgb,c);
~~~

The directional method takes its main axis from the region covariance. The regional soft mask applies a periodic [1 2 1]/4 smoothing in the spectral plane to the normalised residual weights. The maximum-suppression rule of the masks avoids a second multiplier on overlapping conjugate lobes. The local default uses a single 7×7 spectral background per window. The global V5 branch keeps using the multi-scale background. The spectral scales of the local branch can be changed with config.localOverrides.
