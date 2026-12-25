# Synthetic V3 independent test evaluation

240 image pairs, 10 independent sources and 24 degradations per source. Run device `mps`. The degraded input, the frozen M2 and the seed-2026 M3 V2 were evaluated on the same images. The checkpoint hashes and architecture settings matched the frozen profiles. Model selection had been completed at the validation stage.

| Model | Mean PSNR (dB) | SSIM | MAE | MSE |
|---|---:|---:|---:|---:|
| Identity | 27.9527 | 0.79706 | 0.044802 | 0.0041462 |
| M2 Final | 34.2633 | 0.92978 | 0.021032 | 0.0012261 |
| M3 V2 Frozen | 34.4748 | 0.93258 | 0.020802 | 0.0011987 |

The mean PSNR difference of the hybrid over M2 is **+0.2116 dB**. The 95% interval of a 10,000-repeat bootstrap that resamples sources as blocks is **[+0.1109, +0.3151] dB**. The mean difference is positive for 9/10 sources. The number of samples where the hybrid falls more than 0.1 dB behind M2 on the same image is **6/240**.

[Model summary](model_summary.csv) · [Per-image data](per_image_metrics.csv) · [Moiré types](moire_type_summary.csv) · [Severity groups](severity_summary.csv) · [Source differences](paired_source_comparison.csv) · [Confidence intervals](bootstrap_confidence_intervals.csv) · [Frozen profile record](frozen_profiles.json).

This measurement is for synthetic degradations. Performance on real camera and screen captures must be measured on separate data.
