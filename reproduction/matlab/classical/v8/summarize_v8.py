"""Build the V8 Turkish report and reproducible diagnostic tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "outputs" / "classical_v8"


def f(value, n=4, sign=False):
    if round(value, n) == 0:
        value = 0.0
    return format(value, f"{'+' if sign else ''}.{n}f").replace("-", "−")


def scene_interval(data, value):
    means = data.groupby("SceneID")[value].mean().to_numpy()
    index = np.random.default_rng(8802).integers(len(means), size=(10000, len(means)))
    low, high = np.quantile(means[index].mean(axis=1), [.025, .975])
    return pd.Series({"SceneMean": means.mean(), "Low95": low, "High95": high, "SceneCount": len(means)})


def energy_tables(channels):
    patch = channels.groupby(["ID", "SourceID", "SceneID"], as_index=False)[["MSE", "CenteredMSE", "DCEnergy"]].mean()
    patch["DCShare"] = patch.DCEnergy / patch.MSE
    rows = []
    levels = {"patch": "ID", "source": "SourceID", "scene": "SceneID", "all": "All"}
    for name, field in levels.items():
        for label, d in patch.assign(All="Development").groupby(field, sort=False):
            rows.append({"Level": name, "Group": label, "Patches": len(d), "MeanMSE": d.MSE.mean(),
                         "MeanCenteredMSE": d.CenteredMSE.mean(), "MeanDCEnergy": d.DCEnergy.mean(),
                         "MeanPatchDCShare": d.DCShare.mean(), "PooledDCShare": d.DCEnergy.sum() / d.MSE.sum(),
                         "MedianPatchDCShare": d.DCShare.median(), "MinPatchDCShare": d.DCShare.min(),
                         "MaxPatchDCShare": d.DCShare.max()})
    return patch, pd.DataFrame(rows)


def bench_summary(d, stage):
    rows = []
    for name, data in d.groupby("Algorithm", sort=False):
        gain = data.DeltaPSNR
        rows.append({"Stage": stage, "Algorithm":name, "Patches":len(data), "Sources":data.SourceID.nunique(),
                     "PSNR":data.PSNR.mean(), "SSIM":data.SSIM.mean(),
                     "MeanDeltaPSNR":gain.mean(), "MedianDeltaPSNR":gain.median(),
                     "MeanDeltaSSIM":data.DeltaSSIM.mean(),
                     "ImprovedPct":100*(gain>.1).mean(),"DegradedPct":100*(gain<-.1).mean(),
                     "SeverePct":100*(gain<-.5).mean(), "MedianRuntime_s":data.Runtime_s.median(),
                     "P95Runtime_s":data.Runtime_s.quantile(.95),
                     "MeanCenteredMSE":data.CenteredMSE.mean(),"MeanGradientRMSE":data.GradientRMSE.mean(),
                     "MeanChromaRMSE":data.ChromaRMSE.mean(),"HighFrequencyRatio":data.HighFrequencyRatio.mean(),
                     **scene_interval(data,"DeltaPSNR").to_dict()})
    return pd.DataFrame(rows)


def main():
    diag = pd.read_csv(OUT / "photometric_residual_analysis.csv")
    channels = pd.read_csv(OUT / "photometric_residual_channels.csv")
    oracle = pd.read_csv(OUT / "photometric_oracle_per_patch.csv")
    assert len(diag) == 40 and len(channels) == 120 and len(oracle) == 600
    assert not oracle.duplicated(["ID", "Algorithm"]).any()
    assert channels.ClosureError.max() < 1e-12
    patch, energy = energy_tables(channels)
    energy.to_csv(OUT / "residual_energy_decomposition.csv", index=False)
    scene = energy.query("Level=='all'").iloc[0]
    o = oracle.groupby("Algorithm", sort=False).mean(numeric_only=True)
    for name, data in oracle.groupby("Algorithm",sort=False):
        for col, val in scene_interval(data,"InnerDeltaPSNR").items():
            o.loc[name,col]=val
    o.to_csv(OUT / "photometric_oracle_summary.csv")
    align = diag[["ID","SourceID","SceneID","dx","dy","GradientObjectiveBefore","GradientObjectiveAfter"]].copy()
    align["MagnitudePx"] = np.hypot(align.dx,align.dy)
    align["AtBound"] = (align[["dx","dy"]].abs()==3).any(axis=1)
    align = align.merge(oracle.pivot(index="ID",columns="Algorithm",values="InnerDeltaPSNR")[
        ["O5_Translation","O6_Color_Translation","ShiftRoundtrip"]],left_on="ID",right_index=True)
    align.to_csv(OUT / "alignment_diagnostics.csv",index=False)
    transfer = pd.read_csv(OUT / "photometric_transfer_diagnostics.csv")
    assert len(transfer) == 40
    wide = oracle.pivot(index=["SceneID","ID"],columns="Algorithm",values="InnerDeltaPSNR").reset_index()
    margins=[]
    for left,right in [("O2_Affine","O1_Offset"),("O6_Color_Translation","O3_Color"),
                       ("O8_Color_Amplification","O7_Color_Attenuation"),("O9_Color_Phase30","O8_Color_Amplification")]:
        wide["Difference"]=wide[left]-wide[right]
        margins.append({"Left":left,"Right":right,"PatchMean":wide.Difference.mean(),
                        **scene_interval(wide,"Difference").to_dict()})
    pd.DataFrame(margins).to_csv(OUT / "oracle_marginal_effects.csv",index=False)
    sensitivity = pd.read_csv(OUT / "metric_sensitivity.csv")
    keep_metrics = ["PSNR","SSIM","CenteredMSE","CenteredPSNR","GradientRMSE","ChromaRMSE",
                    "InnerPSNR","AlignedPSNR","AlignedSSIM","HighFrequencyRatio","HighFrequencyRMSE"]
    m = sensitivity.groupby("Algorithm",sort=False)[keep_metrics].mean()
    m.to_csv(OUT / "metric_sensitivity_summary.csv")

    decision = json.loads((OUT / "frozen_v8_candidate.json").read_text())
    history = pd.read_csv(OUT / "optimization_history.csv")
    dev = pd.read_csv(OUT / "development_metrics.csv")
    assert len(history) == decision["CandidateCount"]
    assert len(dev)==40*(3+len(history))
    benches = [bench_summary(dev,"development")]
    if decision["ValidationGate"]:
        val = pd.read_csv(OUT / "validation_metrics.csv")
        assert len(val)==244*4
        benches.append(bench_summary(val,"validation_frozen"))
    summary = pd.concat(benches)
    summary.to_csv(OUT / "algorithm_summary.csv", index=False)
    h = history.set_index("Algorithm")
    pick = history[history.Selected.astype(bool)].iloc[0]
    best = history.sort_values("MeanDeltaPSNR",ascending=False).iloc[0]
    baseline = summary.query("Stage == 'development' and Algorithm == 'V7_B'").iloc[0]
    o5=o.loc["O5_Translation"]; o6=o.loc["O6_Color_Translation"]
    o3=o.loc["O3_Color"]; o7=o.loc["O7_Color_Attenuation"]; o8=o.loc["O8_Color_Amplification"]
    gain = pd.read_csv(OUT / "real_gain_diagnostics.csv")
    control = pd.read_csv(OUT / "spectral_controls.csv")
    gains = gain.groupby("Algorithm",sort=False)[["PeakGain","MeanPositiveGain","RelativeBoostEnergy"]].mean()
    gains.to_csv(OUT / "real_gain_summary.csv")
    raw = m.loc["Identity"]
    v7 = m.loc["V7_Final"]
    quant = patch.DCShare.quantile([.25,.5,.75])
    score_interval = summary[summary.Algorithm==pick.Algorithm].iloc[0]
    oracle_lines = "\n".join(
        f"| {name} | {f(r.InnerPSNR,3)} | {f(r.InnerDeltaPSNR,3,True)} | {f(r.InnerDeltaSSIM,4,True)} "
        f"| {f(r.InnerMSE,6)} | {f(r.InnerMAE,5)} | {f(100*r.SpectrumDC,1)} |"
        for name,r in o.iterrows()
    )
    pilot_lines = "\n".join(
        f"| {r.Algorithm} | {f(r.MeanDeltaPSNR,4,True)} | {f(r.MeanDeltaSSIM,5,True)} | "
        f"{f(r.ImprovedPct,1)} | {f(r.DegradedPct,1)} | {f(r.MedianRuntime_s,3)} |"
        for r in summary.query("Stage=='development'").itertuples()
    )
    moved = int(align.AtBound.sum())
    if decision["ValidationGate"]:
        final = benches[-1].query("Algorithm == @pick.Algorithm").iloc[0]
        validation = f"The frozen candidate gave {f(final.MeanDeltaPSNR,4,True)} dB and {f(final.MeanDeltaSSIM,5,True)} SSIM on 244 validation patches. The configuration was not updated based on this measurement."
    else:
        validation = "The predefined development pass threshold was not met. The locked validation and the independent final test were not run in this round."
    computed_tests = re_test(OUT / "unit_test_summary.txt")
    report=f"""# MoireLab V8 research report

**The constant RGB level difference is the largest measured component of the residual. Reference-based oracle gains are far above the blind pilot.** On the same 10 development sources and 40 fixed FHDMi patches, the RGB channel offset oracle gained {f(o.loc['O1_Offset'].InnerDeltaPSNR,2,True)} dB, the gain and offset oracle {f(o.loc['O2_Affine'].InnerDeltaPSNR,2,True)} dB and bounded translation {f(o5.InnerDeltaPSNR,2,True)} dB. The top-scoring blind pilot candidate, **{pick.Algorithm}**, gave **{f(pick.MeanDeltaPSNR,4,True)} dB and {f(pick.MeanDeltaSSIM,5,True)} SSIM** against the original reference. {validation}

## 1. Residual budget

V7's earlier figure of 70.95% is the arithmetic mean of the DC shares over 40 patches. The remeasurement gives **{f(100*scene.MeanPatchDCShare,2)}%**. When the MSE energies of the same patches are pooled first, the DC share is **{f(100*scene.PooledDCShare,2)}%**. Patch median **{f(100*quant.loc[.5],2)}%**, quartiles **{f(100*quant.loc[.25],2)}–{f(100*quant.loc[.75],2)}%**, extremes **{f(100*patch.DCShare.min(),2)}–{f(100*patch.DCShare.max(),2)}%**. Source and scene shares are reported in separate units. In 120 channel computations, the MSE closed to the mean square plus the population variance. Largest absolute closure error {channels.ClosureError.max():.2e}.

R/G/B gain medians {f(diag.GainR.median(),3)}, {f(diag.GainG.median(),3)}, {f(diag.GainB.median(),3)}. Median fitted shared gamma {f(diag.Gamma.median(),3)}. O2 is higher in PSNR and O3 in SSIM. O3 is a shared colour transform regularised towards identity. The mean share of the 16 strongest non-DC bins of the residual spectrum is {f(100*diag.SpectrumTop16AC.mean(),2)}%. This concentration measure alone does not give a moiré label. After O3, {f(100*o3.SpectrumBelow0015,2)}% of the full-frame residual energy, excluding DC, stays below 0.015 cycles/pixel. At very low frequency, pattern, exposure and scene content can coexist. [Patch photometry](photometric_residual_analysis.csv) · [Channel table](photometric_residual_channels.csv) · [Source and scene energy table](residual_energy_decomposition.csv)

## 2. Photometric and geometric capacity

All spatial metrics below use the same 246×246 inner area. The DC share and spectral bands use the full 256×256 patch. O1–O9 are fitted against the reference and do not enter the blind benchmark ranking.

| Experiment | PSNR | ΔPSNR dB | ΔSSIM | MSE | MAE | DC % |
|---|---:|---:|---:|---:|---:|---:|
{oracle_lines}

Median bounded geometric fit magnitude {f(align.MagnitudePx.median(),3)} pixels. On {moved}/40 patches one axis reached the ±3 bound; there the true size of the translation was not determined. The alignment margin after colour correction, O6−O3, is about {f(o6.InnerDeltaPSNR-o3.InnerDeltaPSNR,3,True)} dB. A reverse second-interpolation check gave {f(o.loc['ShiftRoundtrip'].InnerDeltaPSNR,3,True)} dB. O8−O7 margin **{f(o8.InnerDeltaPSNR-o7.InnerDeltaPSNR,3,True)} dB**. O9−O8 phase margin **{f(o.loc['O9_Color_Phase30'].InnerDeltaPSNR-o8.InnerDeltaPSNR,3,True)} dB**. Phase correction can also compensate local geometric differences and true texture phase. An unbounded complex mask reproduces the reference directly at non-zero bins. [Oracle patch metrics](photometric_oracle_per_patch.csv) · [Oracle means](photometric_oracle_summary.csv) · [Alignment](alignment_diagnostics.csv)

In a separate diagnostic check, an offset fitted from the other three crops of the same source gave {f(transfer.HeldCropOffsetDeltaPSNR.mean(),3,True)} dB on the held-out crop, and an affine gain/offset {f(transfer.HeldCropAffineDeltaPSNR.mean(),3,True)} dB. Worst affine transfer {f(transfer.HeldCropAffineDeltaPSNR.min(),3,True)} dB. There is a photometric component that repeats within a source, but crop-dependent deviations are also large. Since clean pairs were used for the transfer, these values are not blind performance. [Held-out crop calibration check](photometric_transfer_diagnostics.csv) · [Paired oracle margins](oracle_marginal_effects.csv)

## 3. Metric sensitivity

For identity, the original PSNR is {f(raw.PSNR,3)} dB and the centred PSNR {f(raw.CenteredPSNR,3)} dB. Removing the constant colour difference changes the error scale. V7 Final's raw ΔPSNR against identity is {f(v7.PSNR-raw.PSNR,4,True)} dB and its centred difference {f(v7.CenteredPSNR-raw.CenteredPSNR,4,True)} dB. When the same translation is applied to all candidates, the inner-area PSNR difference is {f(v7.AlignedPSNR-raw.AlignedPSNR,4,True)} dB. This translation was not re-optimised for each restoration. The gradient field ignores the offset and stays sensitive to small phase/registration errors. Chroma RMSE measures channel colour separation and the high-frequency norm ratio measures preservation. Over-sharpening spatial detail can also raise the norm ratio. The raw benchmark inputs and references were not changed. [Patch metric sensitivity](metric_sensitivity.csv) · [Summary](metric_sensitivity_summary.csv)

## 4. Blind V8 pilot

{decision['CandidateCount']} controlled configurations were measured on the same development crops, using the original reference metrics. Highest patch mean: {best.Algorithm} with {f(best.MeanDeltaPSNR,4,True)} dB. Top selection score: {pick.Algorithm}. In the same pilot V7-B gave {f(baseline.MeanDeltaPSNR,4,True)} dB. The paired bootstrap interval of the selected V8 on the same scenes is [{f(score_interval.Low95,4,True)}, {f(score_interval.High95,4,True)}] dB. This interval was exposed to model selection on development and is exploratory. {validation}

| Configuration | ΔPSNR dB | ΔSSIM | Improved % | Regressed % | Median s |
|---|---:|---:|---:|---:|---:|
{pilot_lines}

In the same B window, cap=1 gave {f(h.loc['B_cap1'].MeanDeltaPSNR,5,True)} dB and cap=2 {f(h.loc['B_cap2'].MeanDeltaPSNR,5,True)} dB. Blind boosting gave no PSNR increase in this paired check. C's full setting gave {f(h.loc['C_full'].MeanDeltaPSNR,4,True)} dB, the variant without Haar {f(h.loc['C_no_haar'].MeanDeltaPSNR,4,True)} dB and the luminance-only variant {f(h.loc['C_no_chroma'].MeanDeltaPSNR,4,True)} dB. This pilot did not confirm the contribution of adding Haar or of loading onto luminance. DC, conjugate symmetry, the gain bound and AC correction energy were tested for the local B masks. On sample chroma blocks, the blind B cap=2 masks had a mean peak gain of {f(gains.loc['B_cap2'].PeakGain,5)} and a mean positive AC correction energy norm ratio of {f(100*gains.loc['B_cap2'].RelativeBoostEnergy,4)}%. This difference shows how much of the +gain range used by oracle O8 the blind method can use. In the sharp-step check, the spectral correction peak deviation was {f(control.query("Control=='Step'").MaxDeviation.max(),6)}, and the white-noise standard deviation ratio was at most {f(control.query("Control=='WhiteNoise'").StdRatio.max(),6)}. [Optimisation](optimization_history.csv) · [Blind algorithm summary](algorithm_summary.csv) · [Real mask measurements](real_gain_diagnostics.csv) · [Spectral controls](spectral_controls.csv)

## 5. Model recommendations and reproduction

Independent capture calibration should be done for the channel offset and tone response. The bounded phase experiment can be repeated on a geometrically verified subset with the same amplification bound. These two checks are needed to judge what M2 V3/V4 and M3 V4/V5 can learn. M2 V2 was designed as a smaller fixed-ceiling comparison. [AI equations and ablation plan](ai_architecture_recommendations.md) · [V8 mathematical model](v8_mathematical_model.md)

{computed_tests}. From the project root, in MATLAB `setup; reproduce_v8` and `.venv/bin/python matlab/classical/v8/summarize_v8.py`. Completed blind experiments are checkpointed at patch level. The V7 data protocol was reused directly. [Development manifest](development_manifest.csv) · [Frozen decision](frozen_v8_candidate.json) · [Tests](unit_test_summary.txt) · [Earlier experiment integrity](prior_integrity.txt) · [V7 hash check](v7_integrity.txt)
"""
    (OUT / "final_v8_report.md").write_text(report,encoding="utf-8")
    print(summary[["Stage","Algorithm","MeanDeltaPSNR","MeanDeltaSSIM","DegradedPct"]].to_string(index=False))


def re_test(file):
    lines = file.read_text().splitlines()
    return ", ".join(line.rstrip(".") for line in lines if line.startswith(("Existing:", "V7:", "V8:")))


if __name__ == "__main__":
    main()
