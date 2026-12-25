# Experiment protocol

## Alpha logs

The two archived runs use the same Gaussian V1 configuration and 48 validation pairs. The coarse run has 7 alphas × 48 pairs and 14 clean-source evaluations. The fine run has 9 alphas × 48 pairs and 18 clean-source evaluations. Alphas 5 and 6 are shared by both runs. The combined sweep does not recompute these configurations. Historical run times belong to their own runs.

## Parameter selection

The first coordinates are alpha and the local background window. Peak and notch coordinates are changed one at a time. The full profile makes a second pass. Gaussian and Butterworth are separate branches. A balanced candidate needs precision ≥ 0.90, clean mean SSIM ≥ 0.99 and a degraded-pair rate ≤ 5%. Eligible candidates are ranked by PSNR, F1 and time, in that order. The Pareto table compares all candidates on the measured objectives.

## Measurements

- The frequency-accuracy scope covers the single, multi, color and off-bin models. This scope differs from the earlier three-model detection benchmark.
- For samples with a point-frequency label, the three classical notches that use the oracle are reported separately. The blind results on the same sample subset are in point_model_comparison.csv.
- SSIM and PSNR are computed against known clean pairs. In the Fourier timing benchmark, the median and spread are taken after a warm run.
- MoireProjectionRemaining is the coefficient of the reconstruction residual along the observed synthetic residual. Edge and chrominance error metrics track the loss of natural structure.
- The validation and test splits of Dataset V2 contain two and three independent sources respectively. The results are a pilot.

## Working memory and time

The sliced MATLAB median path avoids allocating the full neighbourhood array for the whole image at once. The optional Apple Silicon MEX component derives a rank index from the sorted spectral samples and updates the rank histogram of the periodic neighbourhood as the window slides. The median is the middle order statistic of the histogram. The component was tested to match MATLAB and the reference computation bit for bit for the same spectrum and window size. If no suitable MEX exists for the platform, the bounded-buffer MATLAB path is used. To compile it for your own MATLAB installation, call build_spectral_median_mex.

The Fourier inverse-transform tolerance, FFT accuracy, median equivalence and restoration time are separate measurements. The RAM values in the result tables are estimates for temporary arrays. The total resident memory of the MATLAB process was not measured.

## Parallel execution

prepare_classical_experiment writes the methods and the data signature to a MAT file. run_classical_experiment_worker processes only the assigned image IDs and writes an atomic checkpoint. After all workers return, run_classical_pipeline merges the stored measurements. Do not point workers that run the same image ID concurrently at the same run directory.
