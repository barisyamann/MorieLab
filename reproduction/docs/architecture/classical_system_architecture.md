# Classical system architecture

restore_moire_image(I,config) takes a normalised image and produces [R,details]. The configuration is created with restoration_default_config(algorithm). The MATLAB interface also accepts an image file. Shared detail fields that do not apply are returned empty or NaN.

| Method | Normal call | Processing |
|---|---|---|
| V1 | adaptive_moire_filter | Historical circular notch |
| V1 FFT | adaptive_moire_filter_optimized | V1 detection, vectorised transform |
| V2/V3 | advanced_moire_filter | Global detection, selectable mask |
| V4 | multiscale_local_filter | Hann analysis, overlapping synthesis |
| V5 | hybrid_classical_moire_filter | Global, local, two sequential, parallel or automatic |

In the local method, block peak information, orientations and accumulation weights are stored. In global and parallel results the global spectrum is accessible. Sequential fusion can suppress twice, so it is a separate experimental condition. Parallel fusion computes both candidates from the source image and applies the same pixel weight to all colour channels.

## Fourier path

1. Zero-pad the bottom and right of the image to a power of two.
2. Use cached radix-2 butterflies along the spatial axes.
3. Shift the spectrum so that the DC component is in the centre.
4. Detect from the original or the Hann-windowed spectrum.
5. Apply the real, conjugate-symmetric mask to the original spectrum.
6. Take the IFFT with the conjugate FFT identity, crop the padding and clip the output range.

clear_fourier_cache resets the FFT plans, frequency grids and the active validation cache. MATLAB FFT functions are used in reference benchmark and validation code. The new algorithms do not use toolbox detection, filters or colour transforms.

## Data and experiments

Dataset V2 splits 14 distinct sources into train 9, validation 2 and test 3. Eight models and three levels produce 336 image pairs. A source appears in only one split. The synthetic parameters live in the evaluation and oracle benchmark functions. The pipeline takes an image and a fixed configuration. After validation selection, the method configurations are saved to a MAT file before measurement.

run_adaptive_optimization turns candidate parameters into a JSON key, saves each candidate with an atomic MAT checkpoint and removes duplicates. The success threshold is ±0.001 dB. If both PSNR values are infinite, the change is zero. Frequency matching uses a two-bin tolerance and is done per channel. Spatial, curved and localized results are examined through ΔPSNR, ΔSSIM and residual projection.
