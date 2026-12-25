# V6 experiment results

## Data and experiment protocol

Dataset V3 contains 50 sources chosen from the original BSDS500 splits. From each source, 24 samples were generated with eight moiré models at three severities. The development split has 30 sources and 720 pairs, validation 10 sources and 240 pairs, and the final test 10 sources and 240 pairs. The source-level split, similarity check, and file and metadata validation are complete. The previously inspected V2 test sources were not put into this test split. [BSDS500 source page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html)

The earlier V2 results are kept in the archive. The V3 benchmark compares methods on the same images. Point-frequency matching is done with a two-FFT-bin tolerance for the single, multi, color and off-bin models. After selection on the validation subset, the MATLAB and JSON configuration records were frozen.

## Constrained validation selection

On 48 pairs from two sources, with the same Butterworth notch mask, Fast V1 gave a mean of +2.583 dB, pure statistical detection +1.034 dB, and the MAD + statistical combination with w = 0.75, alpha = 5 gave +4.919 dB. The selected combination had 100% precision and 49.52% recall. On the same peaks, exact neighbourhood-median correction gave +5.074 dB and an 80%-weighted soft correction gave +3.445 dB.

In a controlled 64-pixel local run on the spatial sample, the oracle-fixed mask gave +5.96 dB, the oracle-adaptive mask +14.20 dB, the blind-fixed mask +1.06 dB and the blind-adaptive mask −0.19 dB. On the localized sample both blind results were negative. The measured minimum overlap denominator is positive. The oracle conditions measure the effect of the frequency information.

In a 24-pair local comparison, V4 gave −3.526 dB and a 70.83% degradation rate. The 128-pixel candidate with confidence and neighbour checks gave +0.026 dB, 0% degradation and a clean SSIM of 1.00. This small contribution was evaluated as a separate option in V6.

## Real-image benchmark

**BLOCKED.** UHDM's public test release consists of multi-part compressed archives. No release path giving access to 20–30 individual aligned pairs was found. RDNet's public GitHub RGB test folders contain placeholder text files. The repository asks for the images to be fetched from external data services. No real pairs with verified alignment could be obtained in this run. The synthetic V3 records were not used as real camera measurements. [UHDM source page](https://xinyu-andy.github.io/uhdm-page/) · [RDNet data terms](https://github.com/tju-chengyijia/RDNet#dataset)

## Full validation and independent test

In MATLAB R2026b, **153 tests passed**, with zero failed and zero incomplete tests. **4,560 method-sample evaluations** were recorded: 240 × 10 in the full validation run and 240 × 9 in the independent test.

| Method | Validation ΔPSNR | Test ΔPSNR | Degraded on test | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| Fast V1 | +4.268 dB | +4.632 dB | 0.42% | 96.30% | 44.07% | 60.47% |
| V2 | +3.621 dB | +4.134 dB | 0% | 100.00% | 41.62% | 58.78% |
| V3 | +3.624 dB | +4.134 dB | 0% | 100.00% | 41.62% | 58.78% |
| V4 | -3.951 dB | -4.795 dB | 73.33% | — | — | — |
| V5 | -2.550 dB | -3.058 dB | 62.92% | — | — | — |
| V6 statistical detection | +5.465 dB | +5.500 dB | 0.42% | 93.15% | 56.31% | 70.19% |
| V6 statistical + spectral | +5.596 dB | +5.563 dB | 0.42% | 93.15% | 56.31% | 70.19% |
| V6 statistical + spectral + local | +5.609 dB | +5.559 dB | 2.50% | 93.15% | 56.31% | 70.19% |

The mean clean test SSIM of Fast V1 and global V6 was 0.99999711 and 0.99999714 respectively. Both produced frequency candidates on one of the ten clean sources. Compared with Fast V1, V6 gave a **+0.93 dB** higher mean improvement on test and a **+9.72 percentage point** F1 increase. Precision fell by **3.15 percentage points**. The median total test time was **183.48 ms** for global V6 and **93.61 ms** for Fast V1. The wall-clock measurements of the parallel MATLAB workers include the system load of the same run.

The local branch moved the test mean of the spatial model to **+0.036 dB**. Over the whole test the mean improvement was +5.559 dB and the degradation rate 2.50%. The local branch produced block peak candidates on all ten clean test sources and its median run time was **932.45 ms**. Fast V1 is the user default. The local branch is off in V6's standard configuration.

In the full validation ablation table, spectral correction alone gave the highest mean, **+5.914 dB**. This configuration is in the validation ablation table. The final test method list was fixed in advance. The independent ATBF adaptation gave **+0.590 dB** and **6.25% degradation** on the same 48-pair literature sub-experiment.

- [Full run report](../../outputs/classical_v6/final_v6_Jrt3tR/final_classical_report.md)
- [Test summary](../../outputs/classical_v6/final_v6_Jrt3tR/algorithm_summary.csv) · [Ablation](../../outputs/classical_v6/final_v6_Jrt3tR/ablation_summary.csv) · [ATBF comparison](../../outputs/classical_v6/final_v6_Jrt3tR/literature_reference_comparison.csv)
- [Metric plots](../../outputs/classical_v6/final_v6_Jrt3tR/figures/algorithm_comparison.png) · [Failure-case gallery](../../outputs/classical_v6/final_v6_Jrt3tR/restored/lowest_001147.png)

The lowest V6 result was **-0.005 dB**, on pair 001147, labelled localized and mild. This sample and the median and highest-improvement samples were exported with the same gallery criteria.
