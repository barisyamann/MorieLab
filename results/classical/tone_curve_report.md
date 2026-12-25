# Closing the MSF_CRMD classical pipeline · tone-curve stage, luma notch attempt and error budget

16 December 2026. This work is the last step of the classical pipeline. The existing MSF_CRMD code, coefficients and results were not changed. The new stage was added to `msf_crmd_restore` as an explicitly selected option. All choices were made on `data/real_full/train` only (249 frames). Validation (61 frames, 54 scenes) was measured once, at the end.

## 1. Why this step: where the error comes from on FHDMi

Oracle decomposition using the clean reference (61 validation frames, [scripts](diagnostics/)):

| Correction fitted against the reference, without touching the moiré | ΔPSNR |
|---|---:|
| Raw input | 17.78 dB |
| Per-channel offset | +3.5 dB |
| 3×3 colour matrix + offset | +5.0 dB |
| Cubic tone curve | +6.0 dB |
| Tone curve + smooth vignette | +7.9 dB |
| Same tone model, fitted once on train and applied to validation | +0.8 – +1.0 dB |

- After global colour correction, about 88% of the remaining error energy is luma and 12% chroma. Removing all chroma moiré perfectly would add only ~+0.4 dB of PSNR. MoireOnly's +0.04 dB sits inside this ceiling.
- Tone, white balance and exposure differences change from capture to capture. So on FHDMi most of the +5–6 dB target is a blind tone-estimation problem, not a pattern-filtering problem.

## 2. Tone-curve stage (`photometric_model = 'tone'`)

For each channel, `out_c = Σ_k hat_k(x_c)·θ_ck + Σ_{c'≠c} β·x_c' + Σ_j s_j(u,v)·(a_j + g_j·x_c) + d0 + d1·x_c + d2·x_c²` is used. The model consists of:

- a 13-knot piecewise-linear curve,
- a cross-channel term,
- a 5-basis additive and multiplicative vignette field.

All coefficients are linear and quadratic functions of 45 global features taken from 8×8 block means of the input (percentiles, mean/std, chroma, dark/bright ratios, 3×3 regional luma). Since the model is linear in its weights, the pixel MSE is solved in closed form with ridge regression. The reference image and the FFT are not used.

Selection used 5-fold CV on train (seed 20261216). Score: mean ΔPSNR − 2 × regression rate (< −0.1 dB). Selected model: `full`, quadratic features, λ = 3. Control variants with the same features and CV:

| Part that varies per image | CV ΔPSNR | CV regressions |
|---|---:|---:|
| DC only (logic of the v2 DC branch) | +1.77 dB | 18% |
| DC + vignette | +1.78 dB | 19% |
| Structured curve | +1.86 dB | 19% |
| **Full curve + vignette (selected)** | **+1.94 dB** | **17%** |

The curve shape added only ~+0.17 dB over DC. The real limit is how well the exposure can be estimated blindly from the input. [CV table](cv_selection.csv)

## 3. Validation result (single measurement)

| Method | PSNR | ΔPSNR | Regressions | ΔSSIM-Y | Tone-normalised ΔPSNR | Chroma error-band reduction |
|---|---:|---:|---:|---:|---:|---:|
| MSF MoireOnly (existing) | 17.82 | +0.041 | 1.6% | +0.0078 | +0.122 | 38.2% |
| Tone stage only | 20.01 | +2.231 | 11.5% | +0.0221 | +0.416 | −6.6% |
| **MSF + tone (Full_Tone)** | **20.07** | **+2.288** | **11.5%** | **+0.0291** | **+0.524** | **28.8%** |
| MSF Full (existing, DC) | 20.12 | +2.339 | 14.8% | +0.0257* | – | – |

\*The SSIM of the existing Full was measured with MATLAB `ssim`. The other rows use `skimage` Gaussian SSIM and cannot be compared one to one. The PSNR of the MoireOnly row matched the archived MATLAB result to within 4×10⁻⁷ dB. Tone-normalised PSNR is for diagnosis only: the best 3×3 colour transform from output to reference is fitted with an oracle.

- **Paired comparison (Full_Tone − Full):** −0.051 dB, scene-bootstrap 95% interval **[−0.297, +0.303]**. The new stage is better on 31/61 frames. The difference is not statistically distinguishable.
- **Regression rate:** dropped from 14.8% to 11.5%.
- **Clean-input control:** the mean rose from 22.94 dB to 24.82 dB.
- **Worst frame:** got worse, from −1.85 dB to −4.82 dB. The more flexible curve makes harsher errors when the blind estimate is wrong.

**Decision:** The default Full behaviour (`'dc'`) was not changed. `'tone'` was added as an option that can be chosen explicitly when the regression rate and the clean control matter. No setting was changed after looking at validation.

## 4. Chroma-guided luma notch: negative result, not added

Chroma spectral peaks were found in every 512×512 Hann tile. The luma spectrum was reduced to the local background level only at these bins and only when luma also had excess energy there. On 14 train frames (on the Stage 1 output), tone-normalised PSNR regressed for all 3 settings: −0.12 to −0.16 dB, and down to −0.77 dB on a single frame. Meanwhile luma band power dropped by 9–16%, while only 0.17–0.98% of the bins were touched. The lowest PSNR on clean inputs was 27.4 dB. Conclusion: on FHDMi most of the luma energy that coincides with chroma peaks is also in the reference, so it is real content (text, interface patterns, texture). The method was not added. [Log](../luma_notch/train_dev_results.log) · [Prototype](../../../python/classical/luma_notch.py)

## 5. Closing state of the classical pipeline

- **Blind classical ceiling:** on full FHDMi frames the blind classical chain saturates at ~+2.3 dB. The DC, curve and vignette variants all gave +1.8–1.9 dB in CV and +2.2–2.3 dB on validation. This limit cannot be passed without estimating the capture-specific exposure better from a single frame.
- **Pure moiré suppression:** visible chroma moiré drops by 38% (MoireOnly). Its contribution to PSNR is structurally small.
- **What to expect from a deep model:** the remaining gap is a tone estimate that understands the scene content, and separating luma moiré from content. This should be handled as a tone branch in the M3 hybrid design.

## Reproduction

```bash
.venv/bin/python -m python.classical.fit_tone_curve            # train CV + frozen model
# Stage 1 outputs: MATLAB msf_crmd_restore (MoireOnly), as 16-bit TIFF
.venv/bin/python -m python.classical.eval_tone_validation --stage1 <tiff_dir>
```

```matlab
setup; addpath('outputs/classical_final')
[J, d] = restore_classical_release('screen.png', 'full-tone');  % new option
[J, d] = restore_classical_release('screen.png', 'full');       % unchanged
test_msf_crmd                                                    % 9/9
```

Files:
- [model](tone_curve_model.json)
- [MATLAB implementation](../../../matlab/classical/msf_crmd/msf_crmd_tone_curve.m)
- [parity fixture](parity_fixture.mat) (MATLAB/Python difference 7.8×10⁻¹⁶)
- [test log](matlab_tests.log)
- [per-image metrics](validation_metrics.csv)
- `train_normal_equations.pkl`: train cache for rerunning the CV
