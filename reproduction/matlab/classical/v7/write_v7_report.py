"""Render the V7 report from the frozen benchmark artifacts."""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "outputs" / "classical_v7"
FINAL = OUT / "final_report"


def fmt(x, decimals=4, signed=False):
    return format(x, f"{'+' if signed else ''}.{decimals}f").replace("inf", "∞").replace("-", "−")


def rows(frame, columns):
    return "\n".join("| " + " | ".join([str(r.Algorithm).replace("_", " ")] +
                                      [fmt(r[k], n, signed) for k, n, signed in columns]) + " |"
                      for _, r in frame.iterrows())


def ci_text(row):
    return f"{fmt(row.Mean, signed=True)} dB, 95% CI [{fmt(row.Low95, signed=True)}, {fmt(row.High95, signed=True)}]"


def main():
    cfg = json.loads((FINAL / "final_v7_config.json").read_text())
    data = pd.read_csv(OUT / "validation/algorithm_summary.csv")
    patches = pd.read_csv(OUT / "validation/per_patch_metrics.csv").query("Algorithm == 'V7_Final'")
    psnr = patches.DeltaPSNR
    examples = [("Largest gain", psnr.idxmax()),
                ("Median change", (psnr - psnr.median()).abs().idxmin()),
                ("Largest drop", psnr.idxmin())]
    panels = " · ".join(
        f"[{name}]({'../visualizations/' + patches.loc[index, 'ID'] + '_panel.png'})"
        for name, index in examples
    )
    real = data.query("Stage == 'real_validation'")
    synth = data.query("Stage == 'synthetic_validation'")
    clean = pd.read_csv(OUT / "clean_preservation/clean_summary.csv")
    ci = pd.read_csv(OUT / "validation/bootstrap_confidence_intervals.csv")
    criteria = pd.read_csv(FINAL / "acceptance_criteria.csv")
    history = pd.read_csv(OUT / "optimization/optimization_history.csv")
    ablations = pd.read_csv(OUT / "ablations/ablation_summary.csv")
    original = pd.read_csv(OUT / "development/pilot_metrics.csv")
    ablation_text = ""
    without_edge = ablations[ablations.Algorithm == "A8_No_edge_protection"]
    if not without_edge.empty:
        other = without_edge.iloc[0]
        full = ablations[ablations.Algorithm == "A0_Full"].iloc[0]
        ablation_text = (f"Removing edge protection changed ΔPSNR from {fmt(full.DeltaPSNR, signed=True)} dB "
                         f"to {fmt(other.DeltaPSNR, signed=True)} dB and regressions from {fmt(full.DegradedPct, 2)}% "
                         f"to {fmt(other.DegradedPct, 2)}%. ")
    c = cfg["Final"]
    m = real.set_index("Algorithm").loc["V7_Final"]
    k = clean.set_index("Algorithm").loc["V7_Final"]
    sy = synth.set_index("Algorithm")
    best = real[real.Algorithm.isin(["V7_A", "V7_B", "V7_C", "V7_D"])].sort_values("DeltaPSNR", ascending=False).iloc[0]
    final = ci.query("Metric == 'OutputPSNR' and Algorithm == 'V7_Final' and Cohort == 'all_validation'").set_index("Reference")
    best_ci = ci.query("Metric == 'OutputPSNR' and Reference == 'Identity' and Cohort == 'all_validation'").set_index("Algorithm").loc[best.Algorithm]
    ssim_ci = ci.query("Metric == 'OutputSSIM' and Algorithm == 'V7_Final' and Cohort == 'all_validation'").set_index("Reference")
    low_pilot_overlap = ci.query("Metric == 'OutputPSNR' and Algorithm == 'V7_Final' and Cohort == 'outside_prior_classical_pilot'").set_index("Reference")
    totals = criteria.groupby("Algorithm").MinimumPassed.sum()
    passed = int(totals["V7_Final"])
    qualified = [a for a, count in totals.items() if a.startswith("V7") and count == 8]
    flags = criteria.query("Algorithm == 'V7_Final'")
    a = original.query("Algorithm in ['A_clean_chroma', 'A_clean_rgb', 'A_tv_chroma', 'A_tv_oriented']").groupby("Algorithm").DeltaPSNR.mean()
    b = pd.read_csv(OUT / "failure_diagnosis/wavelet_diagnostic_groups.csv")
    b_chroma = b[b.Diagnostic == "ChromaShare"].set_index("Group")
    d0 = real.set_index("Algorithm").loc["V7_D"]
    conf_path = OUT / "ablations/confidence_summary.csv"
    if conf_path.exists():
        conf = pd.read_csv(conf_path).set_index("Algorithm")
        names = ("Probe_gate", "Probe_no_gate") if "Probe_gate" in conf.index else ("D_gate", "D_no_gate")
        g, u = (conf.loc[name] for name in names)
        scope = ("No branch qualified for D fusion. A fixed confidence threshold was measured as an exploratory experiment on the final candidate alone. "
                 if names[0] == "Probe_gate" else "")
        gate_text = (scope + f"With gating, regressions were {fmt(g.DegradedPct, 2)}%; with the gate disabled, {fmt(u.DegradedPct, 2)}%. "
                     f"Mean ΔPSNR {fmt(g.DeltaPSNR, signed=True)} and {fmt(u.DeltaPSNR, signed=True)} dB respectively.")
    else:
        gate_text = ("In development no branch passed the threshold for entering fusion. The D configuration returned the input image. "
                     "Under this protocol no data arose on the contribution of an active confidence gate to regressions.")
    h = history[history.Selected.astype(bool)][["Algorithm", "Phase", "Score"]]
    choice = "\n".join(f"- {r.Algorithm} · {r.Phase} · development score {fmt(r.Score, signed=True)}" for r in h.itertuples())
    acceptance = "\n".join(
        f"| {r.Criterion} | {fmt(r.Value)} | {r.Operator} {fmt(r.Minimum, 2)} | {'Passed' if r.MinimumPassed else 'Failed'} |"
        for r in flags.itertuples()
    )
    real_cols = [("InputPSNR", 3, False), ("OutputPSNR", 3, False), ("DeltaPSNR", 4, True),
                 ("InputSSIM", 4, False), ("OutputSSIM", 4, False), ("DeltaSSIM", 5, True),
                 ("ImprovedPct", 2, False), ("DegradedPct", 2, False), ("StrongDegradedPct", 2, False),
                 ("MedianRuntime_s", 4, False), ("P95Runtime_s", 4, False)]
    synth_cols = [("DeltaPSNR", 4, True), ("DeltaSSIM", 5, True), ("ImprovedPct", 2, False), ("DegradedPct", 2, False)]
    ablation_cols = [("DeltaPSNR", 4, True), ("DeltaSSIM", 5, True), ("DegradedPct", 2, False), ("MedianRuntime_s", 4, False)]

    verdict = "V7 reached the real FHDMi acceptance targets." if qualified else "V7 did not reach the real FHDMi acceptance targets."
    full_text = ("The full-resolution pilot for the accepted candidate is [in the measurement table](../full_resolution/pilot.csv)." if qualified
                 else "Patch success was the precondition for the five-image full-resolution and memory pilot. This condition was not met. Two publishable quality profiles for V7-Fast and V7-Quality were not selected.")
    report = f"""# MoireLab V7 results report

**{verdict}** The `{c['label']}` final candidate, frozen in development, gave a mean change of **{fmt(m.DeltaPSNR, signed=True)} dB** and **{fmt(m.DeltaSSIM, 5, True)} SSIM** on 244 real validation patches. Patch improvement rate {fmt(m.ImprovedPct, 2)}%, regression rate {fmt(m.DegradedPct, 2)}%. V7 Final passed {passed} of the eight real quality, statistics and clean-preservation conditions.

## Experiment protocol and quality control

The file hashes of 311 source and target pairs were verified. The 310 image pairs that passed the earlier integrity check had been split into 249 train and 61 validation sources. Development: 10 train sources from the old pilot and 40 fixed crops. Validation: 61 sources, 54 scene groups and 244 fixed crops. 11 validation sources had been seen in the old classical pilot. A 50-source sensitivity analysis is reported separately. Synthetic V3 validation: 240 crops. In the clean experiment, the first crop of each real validation source, fixed in advance, was used. No resize or image-specific parameter selection was done at the benchmark input. 153 existing and 11 new MATLAB tests passed. 249 earlier file/package hash checks matched. [Data protocol](../holdout/protocol.md) · [Tests](unit_test_summary.txt) · [Hash check](prior_integrity.txt)

## 1–2. Earlier filters and oracle

78.44% of the non-DC residual energy is below 0.08 cycles/pixel; the overlap normalised by the clean spectrum is 0.863. On average 70.95% of the residual MSE comes from per-crop constant RGB levels. In the earlier full-resolution measurement, V1 found no peaks on 31 of 33 images and V6 on 24. On the development crops V6 found peaks on 38/40 samples, with a mean ΔPSNR of −0.0557 dB. The complex alignment between the spectrum removed by V6 and the true residual is 0.0045. Small optical registration errors, photometry and very-low-frequency patterns could not be measured separately. [Failure diagnosis](../failure_diagnosis/failure_report.md)

On the same 40 crops, the attenuation oracle gives **+0.5093 dB and +0.03961 SSIM** and the [0,4] amplification oracle **+0.9768 dB and +0.02748 SSIM**. The first difference gives the room for improvement in peak/mask selection, the second the scale of the suppression-only constraint. Phase and DC were kept in both oracles. M2's real multiplier-based mask carries the same capacity questions. [Oracle analysis](../oracle_analysis/oracle_report.md) · [Literature](../research/literature_review.md)

## 3–8. Alternatives, selection and comparison with identity

16 initial configurations, three bounded fine searches and three D fusion variants were run. The selection score depends on mean and median PSNR, SSIM, regressions and severe regressions, clean preservation and time. The configuration was not reselected on real or synthetic validation scores.

{choice}

- **Highest validation mean ΔPSNR** within the V7 families: {best.Algorithm.replace("_", " ")} with {fmt(best.DeltaPSNR, signed=True)} dB. Scene comparison against identity: {ci_text(best_ci)}. Median time {fmt(best.MedianRuntime_s * 1000, 1)} ms. This ranking was measured after the final was selected.
- **Low rank** A's clean-rank RGB and chroma options gave {fmt(a['A_clean_rgb'], signed=True)} and {fmt(a['A_clean_chroma'], signed=True)} dB in development. The TV and rank-M chroma/orientation options gave {fmt(a['A_tv_chroma'], signed=True)} and {fmt(a['A_tv_oriented'], signed=True)} dB. The rank-M hypothesis showed no strong gain in the first sweep.
- **Multi-scale B** The selected B setting is `{cfg['B']['label']}`. In development, the group with an above-median chroma residual share gave {fmt(b_chroma.loc['above_median'].DeltaPSNR, signed=True)} dB and the rest {fmt(b_chroma.loc['at_or_below_median'].DeltaPSNR, signed=True)} dB. These labels are exploratory groups derived from the residual. There are no reliable pattern-type labels for FHDMi. The synthetic pattern and severity breakdown was published.
- **Directional C** All 32/64/128/256 window sizes and 25%/50%/75% overlap options were included in controlled variants. `{cfg['C']['label']}` was selected. Validation ΔPSNR {fmt(real.set_index('Algorithm').loc['V7_C'].DeltaPSNR, signed=True)} dB. This size should be read against the +0.5 dB target.
- **Confidence and D** {gate_text} V7 D mean {fmt(d0.DeltaPSNR, signed=True)} dB.
- **V7 Final and identity** Scene-weighted effect {ci_text(final.loc['Identity'])}. The lower CI bound is {'above' if final.loc['Identity'].Low95 > 0 else 'at or below'} zero. [Optimisation history](../optimization/optimization_history.csv) · [Frozen settings](final_v7_config.json) · [Mathematical model of the families](../research/v7_mathematical_model.md)

## 9–10. Real validation comparison

V7 Final − Global V6 at scene level: {ci_text(final.loc['Global_V6'])}. With the 11 sources that overlap the earlier classical pilot removed, the identity comparison is {ci_text(low_pilot_overlap.loc['Identity'])} and the V6 comparison {ci_text(low_pilot_overlap.loc['Global_V6'])}. SSIM difference of the final against identity {fmt(ssim_ci.loc['Identity'].Mean, 5, True)}, 95% CI [{fmt(ssim_ci.loc['Identity'].Low95, 5, True)}, {fmt(ssim_ci.loc['Identity'].High95, 5, True)}]. 10,000 repeats, paired scene bootstrap, nominal 95% confidence interval. The means in the table are patch-weighted. Since each source has four patches, the source-weighted mean is the same. The scene-level mean deduplicates repeated scenes.

| Method | Input PSNR | Output PSNR | ΔPSNR | Input SSIM | Output SSIM | ΔSSIM | Improved % | Regressed % | Severe % | Median s | P95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{rows(real, real_cols)}

Severe regression < −0.5 dB. Improvement > +0.1 dB, regression < −0.1 dB. [Patch, MSE, MAE and chroma measurements](../validation/per_patch_metrics.csv) · [Source summary](../validation/source_summary.csv) · [Bootstrap results](../validation/bootstrap_confidence_intervals.csv) · [Comparison plot](../visualizations/real_validation.png)

## 11. Clean images and component effects

Final clean-image mean PSNR {fmt(k.OutputPSNR, 3)} dB, PSNR from pooled MSE {fmt(k.PooledMSEPSNR, 3)} dB, SSIM {fmt(k.OutputSSIM, 5)}, MAE {fmt(k.MAE, 6)}, largest absolute pixel error {fmt(k.MaxError, 5)}, chroma RMSE {fmt(k.ChromaRMSE, 6)}. Gradient magnitude ratio {fmt(k.GradientRatio, 5)}, strong-edge retention {fmt(k.EdgeRetention, 5)}, high-frequency norm ratio {fmt(k.HighFrequencyRatio, 5)}. The ideal ratios are 1. The final passed the clean PSNR and SSIM targets. The strong-edge and high-frequency ratios are about 90%, so there is a measurable loss of fine detail. The clean summary table also gives the number of numerically unchanged patches and the PSNR from pooled MSE. Clean-image distributions in the field may differ.

| Ablation | ΔPSNR | ΔSSIM | Regressed % | Median s |
|---|---:|---:|---:|---:|
{rows(ablations, ablation_cols)}

{ablation_text}The ablation of the final covers the low-rank layer and edge protection. [Clean patch measurements](../clean_preservation/clean_preservation.csv) · [Ablation](../ablations/ablation_summary.csv) · [Time](../runtime/runtime_summary.csv)

## 12. Synthetic V3 validation

V7 Final {fmt(sy.loc['V7_Final'].DeltaPSNR, signed=True)} dB, Global V6 {fmt(sy.loc['Global_V6'].DeltaPSNR, signed=True)} dB. The settings frozen on real development were applied unchanged to Synthetic V3. Inference takes the RGB image and the fixed settings. The synthetic test score was not used for selection.

| Method | ΔPSNR | ΔSSIM | Improved % | Regressed % |
|---|---:|---:|---:|---:|
{rows(synth, synth_cols)}

[Pattern and severity breakdown](../validation/synthetic_by_pattern.csv)

## 13. Acceptance criteria

| V7 Final criterion | Measurement | Minimum target | Result |
|---|---:|---:|---|
{acceptance}

Strong targets: +2 dB, +0.04 SSIM, at least 80% improved and at most 5% regressed. [All methods and strong targets](acceptance_criteria.csv)

## 14–15. Remaining limits and transfer

{full_text} An independent FHDMi holdout needs official test membership or verified extra sources beyond the AI/Colab groups. No independent test generalisation was made from these validation results. Regional angular masks still separate low-frequency fields, local chroma deviation and clean texture poorly from a single image.

The next research step is to measure the small registration difference and the colour/tone response of paired captures independently. Measuring the constant DC, very-low-frequency optical bands and the moiré pattern separately helps separate the reference photometry from the restoration strength. For M2, a bounded real gain or a local periodicity prior next to constant DC protection could be a controlled experiment. For M3, chroma/edge confidence maps and bounded corrections can be compared as error analysis or a preservation prior. The benefit of this transfer was not measured on FHDMi. No new AI training was started.

## Reproduction

From the project root in MATLAB: `setup; reproduce_v7_benchmark`. Single-stage example: `reproduce_v7_benchmark("real")`. CSV aggregation: `.venv/bin/python matlab/classical/v7/summarize_v7.py`. Plots: `.venv/bin/python matlab/classical/v7/plot_v7.py`. Report: `.venv/bin/python matlab/classical/v7/write_v7_report.py`. In the visual example panels the top row is corrupted, reference and V7, and the bottom row Global V6, a 4× reference error map and a 20× correction map. {panels}. The V7 entry point `restore_moire_v7(I)` loads the frozen JSON settings. [Change inventory](changed_files.md)
"""
    (FINAL / "final_v7_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
