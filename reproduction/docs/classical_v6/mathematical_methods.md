# V6 mathematical methods

## Radial statistical detection

For the centred custom FFT spectrum F, take the power P = |F|² and the normalised frequency radius r = √(fx² + fy²). Samples other than DC are split into rings about one FFT bin wide. The median power and median radius of each ring are used. The values log(P + ε) are fitted against log(r + δ) with robust linear regression. The initial slope is the median slope of ring pairs. A Huber-weighted refit limits the effect of extreme rings. The natural power model has the form C/(r + δ)^β. The radius offset δ is the inverse of the smallest spatial dimension.

R_stat is the measured log power minus the model log power. The radial and local median residuals are normalised separately with the median and MAD. The final score is w·Z_local + (1−w)·Z_stat. For example, for Z_local = 8, Z_stat = 4 and w = 0.5 the score is 6. The minimum frequency, local maximum, conjugate pairing and peak spacing checks are applied in the existing peak selector. When there are not enough rings, the local score is used. The fit is an approximate natural-image model. Strong, regular natural textures can also look like outliers.

The MATLAB implementation is in fit_natural_spectrum and detect_statistical_moire_peaks. Let P be the number of spectral pixels, K the number of usable rings and B the median window width. The radial weights need an O(K²) initial slope and a fixed number of O(K) linear fits. The portable local-median path processes O(P·B²) neighbourhood values. The Fourier-based work arrays use O(P) memory. The sliced MATLAB median path and, where available, the local median kernel come from the existing implementation.

## Spectral coefficient correction

The magnitudes of the neighbouring coefficients of a frequency region are gathered with periodic coordinates. The whole suspect mask, its conjugate and the DC sample are excluded from the neighbour estimate. The median B is computed from at least three reliable samples. With too few neighbours, the coefficient is kept. With A the observed magnitude and W the mask weight in the unit interval, the new magnitude is A′ = (1−W)A + W·min(A,B).

For example, for A = 10, B = 3 and W = 0.5 the new magnitude is 6.5. The implementation multiplies F by the ratio A′/A. This keeps the observed phase, and no coefficient's magnitude increases. Conjugate gains are equalised, self-conjugate Nyquist coefficients are kept real and DC is preserved. After the custom IFFT the imaginary residue is checked. Keeping the observed phase does not mean that the true phase of the clean image has been found.

estimate_clean_spectral_magnitude and apply_spectral_reconstruction implement these steps. For S suspect bins and window radius r, the median uses S small neighbourhoods of at most (2r+1)² samples. The spectrum and the mask take O(P) memory.

## Confidence-gated local FFT

The existing block extraction, Hann windowing and weighted overlap-add are used. The local frequency is stored in cycles/pixel. For 0.125 cycles/pixel and 64 pixels, the distance from the centre is 8 bins. The agreement between the four nearest blocks accounts for the conjugate sign and Nyquist wrap-around. A block's confidence is bounded by the local peak score and the estimated removed spectral energy. Agreement with nearby blocks adds weight. Reliable global peaks can give a small score boost in the local search. The local score must be sufficient on its own.

The block confidence W, combined with squared Hann weights, enters the formula R = G − W·(G − R_local). For G = 0.8, R_local = 0.4 and W = 0.25, R = 0.7. When W = 0, the input is kept unchanged. Intermediate local block outputs are merged without clipping. conservative_local_filter, compute_neighbor_frequency_confidence and the existing local FFT implementation form this branch. For K blocks of size B×B, K FFTs and a short neighbourhood check are needed. The synthesis arrays scale with the image size. The frequency resolution of the block FFT and consistent peaks in natural textures limit this approach.
