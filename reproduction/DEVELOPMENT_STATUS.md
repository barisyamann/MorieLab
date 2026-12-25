# MoireLab development status

## Current status · 16 December 2026

Validated on 61 full real FHDMi frames, MSF_CRMD Full gave a mean PSNR gain of **+2.339 dB** and Real Calibrated **+2.148 dB**. MSF has a lower AC error, and the confidence interval of the paired PSNR difference contains zero. The MATLAB usage function exposes the `moire-only` and `full` modes as an explicit choice. A new check of the synthetic M2 and M3 V2 weights on the same 244 real patches gave **−0.228** and **−0.233 dB** respectively. The next main step is external validation with other screen/camera pairs and adding the B3 weights trained on real data to the shared benchmark. [Current report and measurements](outputs/project_review/project_status.md)

## Closing the classical pipeline · 16 December 2026

Classical development was closed with this step. Error budget on FHDMi: raw 17.78 dB. A tone curve and vignette fitted against the reference alone give +7.9 dB, while perfect chroma moiré removal gives only ~+0.4 dB. Most of the target is blind tone estimation. A selectable tone-curve stage was added to MSF_CRMD (`photometric_model='tone'`, `'full-tone'` in the usage function). On validation it gives +2.288 dB, equivalent to the existing Full (+2.339 dB). Paired difference −0.05 dB, interval [−0.30, +0.30]. Regressions dropped from 14.8% to 11.5% and the clean control rose from 22.9 to 24.8 dB, but the worst frame got worse. The default was not changed. A chroma-guided luma notch lowered tone-normalised PSNR on train and was not added. MSF tests 9/9. [Closing report](outputs/msf_crmd/tone_curve/report.md)

## Historical development log

MATLAB R2026b Update 1, Apple Silicon. The dataset and historical results are kept in the working directories. The details of the run directories confirm the current deliverable.

| Task | Priority | Status | Code, tests and results |
|---|---|---|---|
| Baseline verification and archive | P0 | COMPLETED | 120/120 baseline tests; 141/141 tests pass in the current package. Full baseline code and a benchmark copy are under archive/baseline_l88cvl84. The older V1 archive is under archive/adaptive_v1. |
| Output collisions and PSNR tolerance | P0 | COMPLETED | Unique run directories are used. Adaptive benchmark improvement means ΔPSNR > 0.001 dB. For equal infinite PSNR values the difference is zero. |
| Coarse and fine alpha logs | P0 | BENCHMARKED | Two run configurations and the sample IDs were verified on 48 validation pairs. The logs were used in the combined sweep. 99 of the 110 unique candidates met all three thresholds. The current best fine mean ΔPSNR is 4.782 dB at alpha 4.75; the best F1 is 0.6569 at alpha 5.25. |
| Window, peak and notch optimisation | P0 | BENCHMARKED | Coordinate search, constraints and Pareto selection. The full run finished with 110 unique candidates. Candidate tables, configurations and plots were saved. |
| Fourier and spectrum filter | P0 | BENCHMARKED | Vectorised radix-2, bounded cache, single forward FFT, early exit for the identity. The full Fourier benchmark and pixel equivalence were verified. |
| Periodic median | P0 | BENCHMARKED | MATLAB slicing that keeps the exact median, plus an optional local histogram. Speed and estimated memory are measured separately per window size. |
| Advanced detection and directional mask | P0/P1 | BENCHMARKED | Radial/multi-scale background, Hann, fractional peaks, toroidal regions and elliptical masks. Controlled fractional-frequency and orientation experiments were logged. An ablation was logged on 48 validation images. |
| Local FFT and overlapping synthesis | P0 | BENCHMARKED | Identity and controlled restoration tests pass. 10 block and overlap configurations were measured on 48 validation images. The positive mean ΔPSNR target was not met for the spatial model. |
| Colour and global/local fusion | P0/P1 | BENCHMARKED | Colour round-trip and blending tests pass. Colour and fusion options were compared on validation and test. V5 did not meet the clean-preservation and degradation targets. |
| Pipeline, ablation and final | P0 | COMPLETED | 48 validation and 72 test samples were processed for a fixed set of 22 methods. 19 ablation methods and 10 local configurations were run separately. CSV, MAT, plots and restored samples are in the final run. |
| Dataset V3, real data, GUI | P1/P2 | TODO | Dataset V2 is a pilot. A new independent source collection and paired real captures were not available in this run. |

## Verified numerical results

- The balanced V1 candidate (Butterworth, alpha 6.25, background 11, order 3) gave +4.024 dB on validation, 92.86% precision and a 0.00% rate of degraded samples.
- In the full validation ablation, the confidence-weighted multi-scale V3 option gave +3.457 dB, 96.15% precision, 0% degraded samples and a clean SSIM of 1.0. The default V3 gave +1.816 dB and degraded 22.92% of the samples.
- In the last single-threaded run the vectorised FFT was 5.83× faster than the iterative implementation at 256×256 and 1.61× faster at 1024×1024. The scalar cached 2-D path was slower at both sizes.
- On eight validation samples, the median warm-repeat V1 restoration time dropped from 1673.55 ms to 318.06 ms. The last run used a single MATLAB thread, the local median path and a concurrent experiment load. The largest pixel difference between V1 and the optimised output was 7.8×10⁻¹⁶.
- For a 15×15 periodic median on a 256×256 spectrum, the estimated working memory is 2.27 MiB on the histogram path instead of the historical 112.5 MiB. In a separate warm measurement the median time dropped from 129.30 ms to 31.50 ms. With a 3×3 window the historical path was faster.
- On a controlled sample shifted by 0.25 bin, Hann plus subpixel refinement reduced the error from 0.3536 bin to 0.0214 bin. With a rectangular window, seven wrong pairs were measured on the same sample.
- For the five elliptical regions in the orientation check, the largest absolute orientation error was 0.193°.

## Limitations and error log

- The first MATLAB start inside the sandbox exited with a NEON error. The same installation was verified with a no-JVM batch run.
- In the first new test run, the centre sample of the synthetic parabola for the fractional peak was set up incorrectly. This input was fixed and the regression was rerun.
- The first Fourier benchmark and quick profile runs logged MATLAB struct-assignment and CSV type-inference errors. In the first plot export of the optimisation, repeated x values across coordinate passes stopped MATLAB's bar function. The computed candidates were kept from the checkpoint and the plot export was fixed.
- In an early eight-sample pilot, V1 measured +4.68 dB while V2 measured −1.64 dB, V3 −2.35 dB and V4 −12.54 dB. That V4 profile used a per-block multi-scale background. The default restoration entry was set to V1 FFT. Stricter masks were measured in an eight-configuration full validation sweep.
- Historical Gaussian coarse and fine timings cannot be compared directly with the timings of the new FFT or median runs.
- Validation contains two independent sources and test three. The balanced V1 FFT did not generalise the validation preservation threshold to test (+3.678 dB with 16.67% degradation). Controlled samples do not replace validation on real camera moiré.

## Final output directories

- [Full classical report](outputs/final/full_20261204_icW0w6/final_classical_report.md) and [performance assessment](docs/report/classical_assessment.md).
- [Optimisation report](outputs/optimization/full_20261204_222719_tpc1302335_5a5d_4b32_9168_74ba8871075f/optimization_report.md).
- [Latest unit test summary](outputs/results/unit_tests_20261204_231401_tp08947a22_001c_4c1c_b259_26554abc7359/unit_test_summary.txt).
- [FFT comparison](outputs/results/fourier_20261204_225012_tp43df14f6_1317_4147_bc75_d6d88e58f11d/fft2_optimization_benchmark.csv).

## Classical V6 development

- **Dataset V3 — COMPLETED.** 30 development, 10 validation and 10 final test sources were taken from the original BSDS500 splits. 1,200 pairs were generated, and the file, content and source metadata checks passed.
- **Statistical detection and spectral correction — BENCHMARKED.** The validator and the blind pipeline are complete. Under constrained validation selection, w = 0.75, alpha = 5 and the exact-median coefficient correction were frozen.
- **Local FFT — BENCHMARKED.** Two block sizes and four oracle/blind conditions were measured on three models. Of two bounded candidate rounds, the 128-pixel confidence-gated branch gave +0.026 dB on a small validation subset and became a selectable comparison branch in V6.
- **Real-image benchmark — BLOCKED.** The UHDM test files are distributed in multi-part archives. No paired images were found in RDNet's directly accessible test folders.
- **Tests.** 141 tests passed at the start. With V6 and the independent ATBF adaptation added, 153 tests passed.
- **Full V6 benchmark and ablation — COMPLETED.** 240 validation and 240 independent test pairs were processed. Global V6 gave +5.563 dB on test, 93.15% precision, 56.31% recall, 70.19% F1 and 0.42% degradation. Fast V1 gave +4.632 dB and 60.47% F1. On the full test the local branch added +0.036 dB for spatial. Because overall degradation was 2.50%, this branch is off in the default V6 configuration.
- [Full V6 report](outputs/classical_v6/final_v6_Jrt3tR/final_classical_report.md) · [Experiment assessment](docs/classical_v6/experimental_results.md) · [Test report](outputs/classical_v6/final_v6_Jrt3tR/unit_test_report.csv).

## Deep learning pipeline: TIP2018 · 18–19 December 2026

- **Data — COMPLETED.** TIP2018 was prepared with the ESDNet protocol ([tip2018_prepare.py](python/data_prep/tip2018_prepare.py)): centre 2/3 crop, resize to 256 pixels, quality control, dHash leak protection. 115,928 training, 2,331 validation and 11,851 test pairs. Shards are on Drive at `MyDrive/MoireLab/datasets/TIP2018/p256`.
- **E1 — COMPLETED.** M3 (2.8M parameters), 60k steps ([m3_tip.py](python/m3_tip.py)). Test TTA: 27.70 dB, +8.05 dB, SSIM 0.867, 1.26% regressions.
- **Reference — COMPLETED.** Published ESDNet weights under the same protocol: ESDNet 29.81 dB (+10.16), ESDNet-L 30.11 dB (+10.46). The paper values must be checked before they are used in the report.
- **Band metric** ([tip_analysis.py](python/tip_analysis.py)). 79% of the input error is tone (low frequency). E1 removes 92.6% of the tone error and 57.9% of the moiré error; ESDNet 97.4% / 67.1%. About 2/3 of the gap to ESDNet comes from tone.
- **E2a — COMPLETED, hypothesis rejected.** Tone gate and 10% identical pairs. Test TTA: 27.60 dB, +7.96 dB (E1 +8.05), SSIM 0.866. Per image, E2a beats E1 on only 44.4% of images. On clean inputs (PSNR ≥ 25, n=741): E1 +3.34 dB / 10.5% regressions, E2a +3.24 dB / 10.0%. Band: tone 92.3%, moiré 57.5% (E1 92.6% / 57.9%). On the images it loses most, the global gate wrongly damps the tone.
- **E2b — READY, not started.** `tex_depth=3` (a deeper TextureNet going down to 32×32), 56 features (7.6M parameters), 150k steps. Setting `tone_gate=False, identity_p=0.0`: it differs from E1 only in architecture, size and training time.
- **Classical method on TIP2018 — COMPLETED (subset).** MSF_CRMD fitted on FHDMi was measured on 1 in every 10 test images (1,186 images) ([tip_classical.py](python/tip_classical.py), [run_msf_crmd_tip2018.m](matlab/classical/msf_crmd/run_msf_crmd_tip2018.m)):
  - MoireOnly −0.02 dB.
  - **Full DC +1.29 dB (20.94 dB)**, 20% regressions.
  - Full Tone +0.99 dB.
  - The moiré-band error does not decrease; the gain comes from tone (37%).
  - Test data locally in `data/tip2018_p256`, outputs in `outputs/tip2018_classical`.
- **E3 (hybrid) — COMPLETED.** Learnable Fourier filter (custom FFT) + M3. Test TTA 27.67 dB, +8.02 dB (E1 +8.05); better than E1 on 48.2% of images; band metric unchanged. A neutral result on real data.
- **Report draft:** [docs/report/tip2018_report.md](docs/report/tip2018_report.md). Literature values were checked against Table 2 of the ESDNet paper.
- **E2b (final hybrid) — RUNNING.** `tex_depth=3`, f = 56, `fourier_front=True`, 150k steps, `runs/TIP_E2b`, 0.245 s/step. VAL: 15k +6.78, 20k +7.39 (E1 at 26k: +7.15). The session dropped after 20k and was resumed on 21 December.
- **Visual panels:** [python/tip_panels.py](python/tip_panels.py) runs locally on CPU (input / classical / M3 runs / target + zoom + spectrum). Needs `best_ema.pt` (E1, E2b) and the E2b `test_metrics_tta.csv`.
- **E2b — STOPPED at 20k.** The Colab session ended at 20k steps; its weights became the starting point of E4.
- **E4 (final hybrid) — COMPLETED · 22 December 2026.** E2b architecture (7.6M); warm start from E2b's 20k `best_ema.pt` weights + 100k steps (A100, 0.251 s/step, PyTorch 2.14.1+cu130). For the Fourier mask: initial bias −4, 5× learning rate, an auxiliary loss on the high-frequency band (`w_fourier=0.1`). `m3_tip` VERSION 2026-12-22b.
  - Test TTA: **29.47 dB, +9.82 dB, SSIM 0.883**, 0.33% regressions; clean inputs +5.09 dB / 2.7% (ESDNet +5.31 / 2.6%). Without TTA 29.25 / +9.60.
  - Band: tone 96.46%, moiré 65.91% (ESDNet 97.4% / 67.1%).
  - **Fourier ablation:** same checkpoint, filter on/bypassed: +0.00001 dB. The auxiliary loss stayed flat at 0.0345 throughout training. The mask is 1 below 0.25 cycles/pixel (99% of the energy) and removes 0.008% of the energy. The input contains less energy than the target at every frequency, so a multiplicative (≤ 1) mask cannot help. The gain comes from capacity + training time.
  - Files: `outputs/tip2018_runs/TIP_E4` (+ `TIP_E1/best_ema.pt`), `checkpoints/e1_best_ema.pt`, `checkpoints/e4_best_ema.pt`; panels in `outputs/tip2018_panels`.
- **Submission:** report/slides in `docs/report/final` (updated with E4), submission package `../MoireLab_teslim` (+ zip).
