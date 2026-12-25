"""Summarize frozen MoireLab V7 runs. Run with the project virtualenv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "classical_v7"
MEASURES = {
    "InputPSNR": "mean", "OutputPSNR": "mean", "DeltaPSNR": "mean",
    "InputSSIM": "mean", "OutputSSIM": "mean", "DeltaSSIM": "mean",
    "MSE": "mean", "MAE": "mean", "ChromaRMSE": "mean", "MaxError": "max",
    "GradientRatio": "mean", "EdgeRetention": "mean", "HighFrequencyRatio": "mean",
    "MaxCorrection": "max", "MeanCorrection": "mean",
}


def summary(frame, groups):
    result = []
    for key, rows in frame.groupby(groups, sort=False):
        values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groups, values))
        row.update(Patches=len(rows), Sources=rows.SourceID.nunique(), Scenes=rows.SceneID.nunique())
        for col, agg in MEASURES.items():
            row[col] = getattr(rows[col], agg)()
        gain = rows.DeltaPSNR
        row.update(
            MedianDeltaPSNR=gain.median(),
            SourceMedianDeltaPSNR=rows.groupby("SourceID").DeltaPSNR.mean().median(),
            ImprovedPct=100 * (gain > .1).mean(),
            DegradedPct=100 * (gain < -.1).mean(),
            StrongDegradedPct=100 * (gain < -.5).mean(),
            MedianRuntime_s=rows.Runtime_s.median(), P95Runtime_s=rows.Runtime_s.quantile(.95),
        )
        result.append(row)
    return pd.DataFrame(result)


def intervals(frame):
    result = []
    cohorts = {"all_validation": frame, "outside_prior_classical_pilot": frame[~frame.PreviousPilot.astype(str).str.lower().isin(["true", "1"])]}
    for cohort, subset in cohorts.items():
        for metric in ("OutputPSNR", "OutputSSIM"):
            wide = subset.pivot(index=["SceneID", "ID"], columns="Algorithm", values=metric)
            assert wide.notna().all().all()
            for base in ("Identity", "Global_V6"):
                delta = wide.subtract(wide[base], axis=0).groupby(level="SceneID").mean()
                index = np.random.default_rng(75142).integers(len(delta), size=(10000, len(delta)))
                observed = delta.to_numpy()[index].mean(axis=1)
                low, high = np.quantile(observed, [.025, .975], axis=0)
                for j, method in enumerate(delta.columns):
                    result.append({
                        "Cohort": cohort, "Reference": base, "Metric": metric, "Algorithm": method,
                        "SceneGroups": len(delta), "Draws": 10000, "Mean": delta.iloc[:, j].mean(),
                        "Low95": low[j], "High95": high[j],
                    })
    return pd.DataFrame(result)


def acceptance(reals, ci, clean):
    real = reals.set_index("Algorithm")
    clean = clean.set_index("Algorithm")
    table = []
    for method in real.index:
        x, c = real.loc[method], clean.loc[method]
        lower = ci.query("Cohort == 'all_validation' and Reference == 'Identity' and Metric == 'OutputPSNR' and Algorithm == @method").Low95.item()
        criteria = {
            "mean_delta_psnr": (x.DeltaPSNR, .5, 2, ">="),
            "mean_delta_ssim": (x.DeltaSSIM, .01, .04, ">="),
            "improved_pct": (x.ImprovedPct, 60, 80, ">="),
            "degraded_pct": (x.DegradedPct, 10, 5, "<="),
            "source_median_delta_psnr": (x.SourceMedianDeltaPSNR, 0, 0, ">"),
            "scene_bootstrap_low95": (lower, 0, 0, ">"),
            "clean_psnr": (c.OutputPSNR, 40, 40, ">="),
            "clean_ssim": (c.OutputSSIM, .98, .98, ">="),
        }
        for name, (value, minimum, strong, comparison) in criteria.items():
            check = {">=": lambda x, y: x >= y, "<=": lambda x, y: x <= y, ">": lambda x, y: x > y}[comparison]
            table.append(dict(Algorithm=method, Criterion=name, Value=value, Operator=comparison,
                              Minimum=minimum, Strong=strong, MinimumPassed=check(value, minimum),
                              StrongPassed=check(value, strong)))
    return pd.DataFrame(table)


def main():
    real = pd.read_csv(OUT / "validation/per_patch_metrics.csv")
    synth = pd.read_csv(OUT / "validation/synthetic_validation.csv")
    clean = pd.read_csv(OUT / "clean_preservation/clean_preservation.csv")
    ablation = pd.read_csv(OUT / "ablations/ablation_patch_metrics.csv")
    assert (len(real), len(synth), len(clean)) == (244 * 8, 240 * 8, 61 * 8)
    for data in (real, synth, clean, ablation):
        assert not data.duplicated(["ID", "Algorithm"]).any()
        assert data.groupby("Algorithm").size().nunique() == 1
    overall = summary(pd.concat([real, synth]), ["Stage", "Algorithm"])
    clean_summary = summary(clean, ["Stage", "Algorithm"])
    pooled = clean.groupby("Algorithm", sort=False).MSE.mean()
    clean_summary["PooledMSEPSNR"] = clean_summary.Algorithm.map(
        pooled.map(lambda mse: -10 * np.log10(mse) if mse > 0 else np.inf)
    )
    clean_summary["NumericallyExactPatches"] = clean_summary.Algorithm.map(
        clean.assign(Exact=clean.MSE <= 1e-24).groupby("Algorithm").Exact.sum()
    )
    ci = intervals(real)
    accepted = acceptance(overall.query("Stage == 'real_validation'"), ci, clean_summary)
    assert len(accepted) == 64

    overall.to_csv(OUT / "validation/algorithm_summary.csv", index=False)
    summary(pd.concat([real, synth]), ["Stage", "SourceID", "Algorithm"]).to_csv(OUT / "validation/source_summary.csv", index=False)
    summary(synth, ["Model", "Severity", "Algorithm"]).to_csv(OUT / "validation/synthetic_by_pattern.csv", index=False)
    ci.to_csv(OUT / "validation/bootstrap_confidence_intervals.csv", index=False)
    accepted.to_csv(OUT / "final_report/acceptance_criteria.csv", index=False)
    clean_summary.to_csv(OUT / "clean_preservation/clean_summary.csv", index=False)
    summary(ablation, ["Algorithm"]).to_csv(OUT / "ablations/ablation_summary.csv", index=False)
    conf = OUT / "ablations/confidence_patch_metrics.csv"
    if conf.exists():
        summary(pd.read_csv(conf), ["Algorithm"]).to_csv(OUT / "ablations/confidence_summary.csv", index=False)
    pd.concat([overall, clean_summary])[["Stage", "Algorithm", "Patches", "MedianRuntime_s", "P95Runtime_s"]].to_csv(
        OUT / "runtime/runtime_summary.csv", index=False
    )

    d = pd.read_csv(OUT / "failure_diagnosis/spectral_diagnostics.csv")
    d[["ID", "LowShare", "ChromaShare", "LocalRmsCV", "DCShare"]].describe().to_csv(OUT / "failure_diagnosis/spectral_quantiles.csv")
    mat = pd.read_csv(OUT / "optimization/optimization_history.csv")
    parts = [pd.read_csv(OUT / f) for f in ["development/pilot_metrics.csv", "optimization/fine_metrics.csv"]]
    b = mat[(mat.Family == "B") & mat.Selected.astype(bool)].Algorithm.iloc[0]
    bpatch = pd.concat(parts).query("Algorithm == @b").merge(d, on="ID")
    groups = []
    for feature in ["LowShare", "ChromaShare", "LocalRmsCV", "DCShare"]:
        rows = bpatch.copy()
        rows["Group"] = np.where(rows[feature] > rows[feature].median(), "above_median", "at_or_below_median")
        h = summary(rows, ["Group"])
        h.insert(0, "Diagnostic", feature)
        groups.append(h)
    pd.concat(groups).to_csv(OUT / "failure_diagnosis/wavelet_diagnostic_groups.csv", index=False)

    cfg = json.loads((OUT / "final_report/final_v7_config.json").read_text())
    print("Final development candidate:", cfg["Final"]["label"])
    print(overall[["Stage", "Algorithm", "DeltaPSNR", "DeltaSSIM", "ImprovedPct", "DegradedPct"]].to_string(index=False))
    print(accepted.groupby("Algorithm").MinimumPassed.sum().to_string())


if __name__ == "__main__":
    main()
