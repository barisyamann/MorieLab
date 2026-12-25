"""Aggregate the measured FHDMi pilot and build a Turkish report."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from config import PROJECT_ROOT

OUT = PROJECT_ROOT / "outputs/real_classical_benchmark_v1"
DATA = PROJECT_ROOT / "data/real_v1_pilot"
SYN = PROJECT_ROOT / "outputs/classical_v6/final_v6_Jrt3tR/algorithm_summary.csv"
FAST, GLOBAL = "fast_v1", "v6_statistical_reconstruction"
LOCAL = GLOBAL + "_local"
METHODS = ["identity", FAST, "v2", "v3", "v4", "v5", "v6_statistical", "v6_reconstruction_only", GLOBAL, LOCAL]


def load(path):
    return pd.read_csv(path, dtype={"ID": str, "PairID": str, "SourceID": str})


def read(label, filename="per_patch_metrics.csv"):
    raw = load(OUT / label / filename)
    return raw, raw[raw.Status.eq("ok")].copy()


def summary(frame, raw):
    result = frame.groupby("Algorithm").agg(
        Samples=("ID", "size"), Sources=("SourceID", "nunique"), MeanInputPSNR=("InputPSNR", "mean"),
        MeanPSNR=("OutputPSNR", "mean"), MedianPSNR=("OutputPSNR", "median"), StdPSNR=("OutputPSNR", "std"),
        MeanDeltaPSNR=("DeltaPSNR", "mean"), MedianDeltaPSNR=("DeltaPSNR", "median"),
        MeanSSIM=("OutputSSIM", "mean"), MeanDeltaSSIM=("DeltaSSIM", "mean"), MeanMAE=("MAE", "mean"),
        MeanMSE=("OutputMSE", "mean"), MeanDetectedPeaks=("PeakCount", "mean"),
        MeanMaskSuppression=("MaskSuppressionRatio", "mean"), MeanAttenuation=("MeanAttenuation", "mean"),
        MedianRuntime_ms=("Runtime_ms", "median"), P95Runtime_ms=("Runtime_ms", lambda x: x.quantile(.95)),
        WorstDeltaPSNR=("DeltaPSNR", "min"), BestDeltaPSNR=("DeltaPSNR", "max"),
        WorstID=("DeltaPSNR", lambda x: frame.loc[x.idxmin(), "ID"]),
        BestID=("DeltaPSNR", lambda x: frame.loc[x.idxmax(), "ID"]),
    )
    for name, mask in {
        "Improved": frame.DeltaPSNR > .1, "Unchanged": frame.DeltaPSNR.abs() <= .1,
        "Degraded": frame.DeltaPSNR < -.1, "StrongDegradation": frame.DeltaPSNR < -1,
    }.items():
        result[name + "Count"] = mask.groupby(frame.Algorithm).sum()
        result[name + "Pct"] = 100 * mask.groupby(frame.Algorithm).mean()
    for field, name in (("PeakCount", "ZeroPeakCases"), ("MaskSuppressionRatio", "IdentityMaskCases")):
        measured = frame.dropna(subset=[field])
        result[name] = measured[field].eq(0).groupby(measured.Algorithm).sum()
    result["TechnicalErrors"] = raw.Status.ne("ok").groupby(raw.Algorithm).sum()
    return result.reindex([name for name in METHODS if name in result.index])


def source_summary(frame):
    return frame.groupby(["Algorithm", "SourceID"]).agg(
        Patches=("ID", "size"), MeanPSNR=("OutputPSNR", "mean"), MeanDeltaPSNR=("DeltaPSNR", "mean"),
        MeanSSIM=("OutputSSIM", "mean"), MeanDeltaSSIM=("DeltaSSIM", "mean"), MeanRuntime_ms=("Runtime_ms", "mean"),
    ).reset_index()


def bootstrap(frame, label):
    eligible = frame[frame.Algorithm.isin([FAST, GLOBAL])]
    paired = eligible.pivot(index=["ID", "SourceID"], columns="Algorithm", values=["OutputPSNR", "OutputSSIM"]).dropna()
    difference = pd.DataFrame({name: paired[field][GLOBAL] - paired[field][FAST]
                               for field, name in (("OutputPSNR", "PSNR"), ("OutputSSIM", "SSIM"))})
    by_source = difference.groupby(level="SourceID").mean()
    v = by_source.to_numpy()
    draws = np.random.default_rng(20261214).integers(0, len(v), (10000, len(v)))
    slopes = v[draws].mean(axis=1)
    by_source.to_csv(OUT / "statistical_analysis" / f"paired_{label}_source_differences.csv")
    return pd.DataFrame({
        "Evaluation": label, "Metric": by_source.columns, "Sources": len(v), "PairedSamples": len(paired),
        "MeanDifference": v.mean(axis=0), "CI_Lower": np.quantile(slopes, .025, axis=0),
        "CI_Upper": np.quantile(slopes, .975, axis=0), "PositiveSources": (v > 0).sum(axis=0),
        "Iterations": 10000, "Seed": 20261214,
    })


def runtime(frame, label):
    fields = ["Runtime_ms", "Fourier_ms", "Detection_ms", "Mask_ms", "Filtering_ms", "IFFT_ms"]
    result = frame.groupby("Algorithm")[fields].agg(["median", lambda values: values.quantile(.95)])
    result.columns = [f"{'Median' if stat == 'median' else 'P95'}_{column}" for column, stat in result.columns]
    result.insert(0, "Evaluation", label)
    return result


def preservation(frame):
    data = frame.assign(FilterActivity=frame.MaxPixelError > 1 / 255)
    result = data.groupby("Algorithm").agg(
        Scenes=("SourceID", "nunique"), IdentityPSNR=("OutputPSNR", "mean"), IdentitySSIM=("OutputSSIM", "mean"),
        MSE=("OutputMSE", "mean"), MAE=("MAE", "mean"), MaxPixelError=("MaxPixelError", "max"),
        MeanPeaks=("PeakCount", "mean"), FalseFilteringActivity=("FilterActivity", "mean"),
        MeanSuppression=("MaskSuppressionRatio", "mean"), MeanColorDeviation=("MeanColorDeviation", "mean"),
        ExactIdentityCount=("OutputMSE", lambda errors: errors.eq(0).sum()),
    )
    result["PSNRFromMeanMSE"] = np.inf
    changed = result.MSE > 0
    result.loc[changed, "PSNRFromMeanMSE"] = -10 * np.log10(result.loc[changed, "MSE"])
    return result


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / "visualizations" / (filename + ".png"), dpi=135, bbox_inches="tight")
    plt.close(fig)


def bars(values, ylabel, filename):
    fig, axis = plt.subplots(figsize=(10, 4.5))
    values.plot.bar(ax=axis, rot=26)
    axis.set_ylabel(ylabel)
    if values.ndim == 2:
        axis.legend(fontsize=8)
    save(fig, filename)


def plots(frame, score, comparison, matched, clean, source):
    bars(score.MeanPSNR, "PSNR (dB)", "01_classical_psnr")
    bars(score.MeanSSIM, "SSIM", "02_classical_ssim")
    bars(comparison[["SyntheticDeltaPSNR", "RealDeltaPSNR"]], "Mean change (dB)", "03_synthetic_real_psnr")
    bars(comparison[["SyntheticDeltaSSIM", "RealDeltaSSIM"]], "Mean SSIM change", "04_synthetic_real_ssim")
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in (FAST, GLOBAL, LOCAL):
        selection = source[source.Algorithm.eq(name)].sort_values("SourceID")
        ax.plot(np.arange(len(selection)), selection.MeanDeltaPSNR, label=name)
    ax.set(xlabel="Source group index", ylabel="Mean PSNR change (dB)")
    ax.axhline(0, color="gray")
    ax.legend(fontsize=7)
    save(fig, "05_source_gain")
    fig, ax = plt.subplots(figsize=(9, 4))
    ranges = np.linspace(frame.DeltaPSNR.min() - .01, frame.DeltaPSNR.max() + .01, 40)
    for name, group in frame[frame.Algorithm.isin([FAST, GLOBAL, LOCAL, "v4", "v5"])].groupby("Algorithm"):
        ax.hist(group.DeltaPSNR, bins=ranges, histtype="step", label=name)
    ax.set(xlabel="PSNR change (dB)", ylabel="Patch count")
    ax.legend(fontsize=7)
    save(fig, "06_gain_histogram")
    bars(score[["ImprovedPct", "UnchangedPct", "DegradedPct"]], "Patch percentage", "07_outcomes")
    bars(score[["MedianRuntime_ms", "P95Runtime_ms"]], "Restoration only (ms)", "08_runtime")
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, row in score.iterrows():
        ax.scatter(row.MedianRuntime_ms, row.MeanDeltaPSNR, label=name)
    ax.set(xscale="log", xlabel="Median restoration (ms)", ylabel="Mean PSNR change (dB)")
    ax.legend(fontsize=7)
    save(fig, "09_quality_runtime")
    if matched is not None:
        bars(matched, "Matched source mean change (dB)", "10_full_vs_patch")
    if clean is not None:
        bars(clean[["MAE", "MSE"]], "Reference change", "11_clean_preservation")
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, group in frame.dropna(subset=["MeanAttenuation"]).groupby("Algorithm"):
        ax.scatter(group.MeanAttenuation, group.DeltaPSNR, s=7, alpha=.35, label=name)
    ax.set(xlabel="Mean spectral attenuation", ylabel="PSNR change (dB)")
    ax.legend(fontsize=7)
    save(fig, "12_attenuation_gain")


def annotate(path, *labels):
    target = path.with_name(path.stem + "_labeled.png")
    if target.exists():
        return
    with Image.open(path) as image:
        result = Image.new("RGB", (image.width, image.height + len(labels) * 24), "white")
        canvas = ImageDraw.Draw(result)
        for index, row in enumerate(labels):
            top = index * 280
            result.paste(image.crop((0, index*256, image.width, (index+1)*256)), (0, top+24))
            for column, name in enumerate(row):
                canvas.text((column*256+5, top+5), name, fill="black")
        result.save(target)


def label_panels():
    folder = OUT / "failure_analysis"
    file = folder / "panel_scores.csv"
    if file.exists():
        for (group, item_id), rows in load(file).groupby(["Group", "ID"]):
            annotate(folder / f"{group}_{item_id}.png",
                     ["Clean", "Corrupted", *[f"{x.Algorithm}  {x.PSNR:.2f} dB | {x.SSIM:.3f}" for x in rows.itertuples()]],
                     ["", "", "Fast V1 error", "Global V6 error", "Alternative error"],
                     ["", "", "Fast V1 mask", "Global V6 mask", "Alternative mask"])
    for file in (OUT / "frequency_analysis").glob("*_RGB?.png"):
        annotate(file, ["Corrupted", "Clean", "Corrupted spectrum", "Clean spectrum", "Detected peaks"],
                 ["Mask", "Filtered spectrum", "Restored", "Removed component", "Reconstruction error"])
    for file in (OUT / "clean_preservation/representatives").glob("*.png"):
        if file.stem.endswith("_labeled"):
            continue
        annotate(file, ["Clean", "Fast V1", "Global V6"], ["", "Fast V1 error", "Global V6 error"],
                 ["", "Fast V1 mask", "Global V6 mask"])


def conservative_scene_groups():
    path = OUT / "dataset_audit/scene_groups.csv"
    if path.exists():
        return pd.read_csv(path).set_index("SourceID").SceneGroup
    original = load(DATA / "source_manifest.csv").drop_duplicates("SourceID")
    thumbnails = []
    parents = list(range(len(original)))
    for name in original.Original_Target_File:
        with Image.open(name) as image:
            thumbnails.append(np.asarray(image.convert("L").resize((64, 36), Image.Resampling.LANCZOS)) / 255.0)
    def vector(image):
        gray = image.flatten()
        edges = np.concatenate((np.diff(image, axis=0).flatten(), np.diff(image, axis=1).flatten()))
        units = [gray-gray.mean(), edges-edges.mean()]
        return [v / max(np.linalg.norm(v), 1e-12) for v in units]
    vectors = [vector(t) for t in thumbnails]
    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index
    links = []
    ids = original.SourceID.to_list()
    for i in range(len(ids)):
        for j in range(i):
            light = float(vectors[i][0] @ vectors[j][0])
            texture = float(vectors[i][1] @ vectors[j][1])
            difference = float(np.abs(thumbnails[i] - thumbnails[j]).mean())
            if light >= .985 and texture >= .94 and difference <= .04:
                parents[root(i)] = root(j)
                links.append((ids[i], ids[j], light, texture, difference))
    pd.DataFrame(links, columns=["Source1", "Source2", "LuminanceCorrelation", "EdgeCorrelation", "MAE"]).to_csv(
        OUT / "dataset_audit/possible_scene_overlap.csv", index=False)
    groups = pd.Series({name: ids[root(i)] for i, name in enumerate(ids)}, name="SceneGroup")
    groups.rename_axis("SourceID").to_csv(path)
    return groups


def repository_verification():
    manifest = OUT / "dataset_audit/prior_classical_sha256.txt"
    previous = [(PROJECT_ROOT / path, digest) for digest, path in
                (line.split("  ", 1) for line in manifest.read_text().splitlines())]
    sources = load(DATA / "source_manifest.csv")
    originals = [*zip(sources.Original_Source_File, sources.SourceSHA256),
                 *zip(sources.Original_Target_File, sources.TargetSHA256)]
    def verify(entries):
        seen = set()
        for file, expected in entries:
            file = Path(file)
            if file in seen:
                continue
            with file.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f"Hash mismatch: {file}")
            seen.add(file)
        return len(seen)
    status = {"PriorReferenceFilesMatched": verify(previous), "OriginalPilotImagesMatched": verify(originals)}
    (OUT / "final_report/repository_verification.json").write_text(json.dumps(status, indent=2) + "\n")
    return status


def render_report(score, comparison, ci, full, matched, clean, source, scene_count):
    final = OUT / "final_report"
    data = load(DATA / "dataset_summary.csv").iloc[0]
    eligible = score.drop("identity")
    winner = eligible.MeanDeltaPSNR.idxmax()
    best = score.loc[winner]
    status = repository_verification()
    overall = score.MeanDeltaPSNR.idxmax()
    pareto = [row.Index for row in eligible.itertuples()
              if not ((eligible.MeanDeltaPSNR >= row.MeanDeltaPSNR)
                      & (eligible.MedianRuntime_ms <= row.MedianRuntime_ms)
                      & ((eligible.MeanDeltaPSNR > row.MeanDeltaPSNR)
                         | (eligible.MedianRuntime_ms < row.MedianRuntime_ms))).any()]
    interval = ci.query("Evaluation == 'patch' and Metric == 'PSNR'").iloc[0]
    ssim_ci = ci.query("Evaluation == 'patch' and Metric == 'SSIM'").iloc[0]
    best_src = source[source.Algorithm.eq(winner)]
    up, down = (best_src.MeanDeltaPSNR > .1).sum(), (best_src.MeanDeltaPSNR < -.1).sum()
    lines = [
        "# MoireLab FHDMi classical algorithm pilot", "",
        f"{int(data.ValidPairs)}/{int(data.CandidatePairs)} candidate pairs are consistent. There are {int(data.Patches)} patch pairs. Using exact clean-reference hashes and a conservative luminance/edge similarity scan, 65 pairs were treated as {scene_count} possible scene groups. The near-duplicate scan can miss different framings and strong lighting changes. The work covers the FHDMi train subset from the first locally available archive parts. [Data audit](../dataset_audit/dataset_integrity_report.md).",
        "",
        f"**Highest filtered patch mean: {winner}.** ΔPSNR {best.MeanDeltaPSNR:+.4f} dB, ΔSSIM {best.MeanDeltaSSIM:+.5f}. {int(best.ImprovedCount)}/{int(best.Samples)} patches improved and {int(best.DegradedCount)} regressed. Threshold ±0.1 dB. On scene means, with the same threshold, {up} groups improved and {down} groups regressed. Median pure restoration {best.MedianRuntime_ms:.2f} ms. Highest mean including the unfiltered control: {overall}.",
        "",
        "| Algorithm | Synthetic ΔPSNR | FHDMi patch ΔPSNR | Synthetic ΔSSIM | FHDMi patch ΔSSIM | Regressions | Median ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples():
        syn = f"{row.SyntheticDeltaPSNR:+.3f}" if pd.notna(row.SyntheticDeltaPSNR) else "—"
        ssim = f"{row.SyntheticDeltaSSIM:+.5f}" if pd.notna(row.SyntheticDeltaSSIM) else "—"
        lines.append(f"| {row.Index} | {syn} | {row.RealDeltaPSNR:+.4f} | {ssim} | {row.RealDeltaSSIM:+.5f} | {row.RealDegradationPct:.2f}% | {row.RealMedianRuntime_ms:.2f} |")
    lines.extend([
        "",
        "Synthetic and real images have different degradation, difficulty and content distributions. The table pairs differences relative to each set's own degraded input. There is no independent synthetic test measurement for reconstruction-only. The comparison covers the classical models.",
        "",
        f"**Global V6 − Fast V1.** Paired PSNR difference over {int(interval.Sources)} scene groups: {interval.MeanDifference:+.4f} dB. 95% source-bootstrap interval [{interval.CI_Lower:+.4f}, {interval.CI_Upper:+.4f}]. SSIM difference {ssim_ci.MeanDifference:+.5f}, interval [{ssim_ci.CI_Lower:+.5f}, {ssim_ci.CI_Upper:+.5f}]. In 10,000 resamples, patches from the same group were kept together. [Statistics](../statistical_analysis/bootstrap_confidence_intervals.csv).",
        "",
        f"**Components.** Fast V1 reported {score.loc[FAST,'MeanDetectedPeaks']:.2f} peaks on average. Since the true moiré coordinates are unknown, these are detection candidates. The patch ΔPSNR difference between V6 statistical-only and global reconstruction is {score.loc[GLOBAL,'MeanDeltaPSNR']-score.loc['v6_statistical','MeanDeltaPSNR']:+.4f} dB. Adding the local stage to global V6 changes it by {score.loc[LOCAL,'MeanDeltaPSNR']-score.loc[GLOBAL,'MeanDeltaPSNR']:+.4f} dB. V5's ΔPSNR is {score.loc['v5','MeanDeltaPSNR']:+.4f} dB. Since V5 changes several components, the contribution of colour processing cannot be isolated.",
        "",
        f"**Speed and quality.** Measured patch quality/time Pareto set: {', '.join(pareto)}. Times exclude I/O, metrics, PNG writing and the outer padding/crop steps on the full image. Fields where the mask or time split is not returned are empty. WorkingDetailBytes is the size of the returned MATLAB detail structure. Peak process memory was not measured. [Timing](../runtime/runtime_summary.csv).",
    ])
    if full is not None:
        lines.extend(["", "**Full resolution.** Fast V1 and Global V6 were measured at the original output size. Right and bottom reflection padding was applied up to the radix-2 working size. A deterministic budget set from the pilot timings was used. On the same sources, the patch PSNR mean and whole-image PSNR are different measurements."])
        for name, row in matched.iterrows():
            lines.append(f"- {name}, {int(full.loc[name,'Samples'])} full images. Patch ΔPSNR {row.PatchMeanDeltaPSNR:+.4f} dB, full-image ΔPSNR {row.FullMeanDeltaPSNR:+.4f} dB. Full-image median {full.loc[name,'MedianRuntime_ms']:.0f} ms. {int(full.loc[name,'ImprovedCount'])} images improved, {int(full.loc[name,'DegradedCount'])} regressed. {int(full.loc[name,'ZeroPeakCases'])} images with zero peaks.")
    else:
        lines.extend(["", "No completed full-resolution measurement is available."])
    if clean is not None:
        lines.extend(["", f"**Clean-reference preservation.** One natural 256×256 crop per exact clean reference. Fast V1 identity MAE {clean.loc[FAST,'MAE']:.6f}, Global V6 {clean.loc[GLOBAL,'MAE']:.6f}. A pixel change larger than one quantisation step was flagged as filter activity. Since exact outputs have infinite PSNR, the arithmetic PSNR mean can also be infinite. ExactIdentityCount and the PSNR change computed from the mean MSE make interpretation easier. Because of possible residue in the references, these are not exact false-peak counts. [Clean preservation](../clean_preservation/clean_preservation_summary.csv)."])
    else:
        lines.extend(["", "No completed clean-reference measurement is available."])
    descriptor = OUT / "frequency_analysis/frequency_descriptors.csv"
    if descriptor.exists():
        spectrum = pd.read_csv(descriptor)
        lines.extend(["", f"**Frequency and error panels.** On the selected extreme samples, the low-frequency share of the image−reference difference energy is {100*spectrum.LowFrequencyDifferenceEnergy.mean():.2f}%, and the share of the 16 most energetic bins is {100*spectrum.Top16DifferenceEnergy.mean():.2f}%. Besides moiré, this difference also includes alignment, colour and display differences. Separate RGB views show residue, masked areas and false-suppression examples. [Frequency panels](../frequency_analysis) · [Extreme samples](../failure_analysis)."])
    if (OUT / "frequency_analysis/spectral_notes.md").exists():
        lines.append("[Per-sample spectral observations](../frequency_analysis/spectral_notes.md).")
    sampled = OUT / "frequency_analysis/synthetic_real_spectrum_sample.csv"
    if sampled.exists():
        spectra = pd.read_csv(sampled).groupby("Dataset")[["Top16Share", "LocalRmsCV", "ChromaticShare"]].median()
        real_spec, synthetic_spec = spectra.loc["FHDMi"], spectra.loc["Synthetic V3"]
        lines.extend(["", f"On the fixed-coverage samples, the median energy share of the first 16 bins is {100*real_spec.Top16Share:.2f}% for FHDMi and {100*synthetic_spec.Top16Share:.2f}% for Synthetic V3. The local RMS coefficient of variation is {real_spec.LocalRmsCV:.3f} and {synthetic_spec.LocalRmsCV:.3f} respectively. The chromatic difference shares are {100*real_spec.ChromaticShare:.2f}% and {100*synthetic_spec.ChromaticShare:.2f}%. These are indicators of frequency spread, locality and colour difference. [Fixed spectrum samples](../frequency_analysis/synthetic_real_spectrum_sample.csv)."])
    test = final / "unit_test_summary.txt"
    if test.exists():
        lines.extend(["", "MATLAB tests " + test.read_text().strip() + ". [Test output](unit_test_summary.txt)."])
    lines.extend([
        "",
        f"**Limits and next training target.** Even for the method with the highest patch mean, {int(best.DegradedCount)} patches regressed relative to the degraded input. This pilot alone does not prove general real-world adequacy. In the next scene-split training, local colour bands and clean texture for M1, broad spectral energy beyond isolated peaks for M2, and unnecessary spatial correction and reference preservation under weak moiré for M3 should be measured separately.",
        "",
        f"Total patch technical error records: {int(score.TechnicalErrors.sum())}. Technical errors are kept in the raw measurement and PSNR regressions in the failure CSV. SHA-256 matched for {status['PriorReferenceFilesMatched']} earlier reference files and {status['OriginalPilotImagesMatched']} original pilot images.",
        "",
        "If the pilot files do not exist yet, run python/prepare_real_classical.py from the project root first. Add matlab/experiments to the MATLAB path and call reproduce_benchmark. The final summaries are produced with python/report_real_classical.py. The MATLAB command reuses the per-image records.",
    ])
    (final / "real_classical_report.md").write_text("\n".join(lines) + "\n")
    (final / "changed_files.md").write_text(
        "# Added files\n\n"
        "- python/prepare_real_classical.py – PNG check, ID matching, alignment scan and patch generation.\n"
        "- matlab/experiments/reproduce_benchmark.m – frozen MATLAB methods and atomic per-image records.\n"
        "- matlab/experiments/real_classical_panels.m – visual and spectral examples.\n"
        "- python/report_real_classical.py – statistics and plots from the measurements.\n"
        "- data/real_v1_pilot/ – manifest, symbolic links and standalone patch PNGs.\n"
        "- outputs/real_classical_benchmark_v1/ – new measurements and reports.\n"
    )


def main():
    for folder in ("final_report", "statistical_analysis", "runtime", "visualizations", "failure_analysis"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    raw, patch = read("patch_benchmark")
    if len(raw) != 10 * len(load(DATA / "patches_256/metadata.csv")) or raw.duplicated(["ID","Algorithm"]).any():
        raise ValueError("Incomplete or duplicate patch benchmark cells.")
    scenes = conservative_scene_groups()
    patch["ExactSourceID"] = patch.SourceID
    patch.SourceID = patch.SourceID.map(scenes)
    assert patch.SourceID.notna().all() and patch.DeltaPSNR.notna().all()
    values = patch.DeltaPSNR
    patch["Category"] = np.select([values>1, values>.1, values>=-.1, values>=-1],
        ["strong_improvement", "improvement", "unchanged", "degradation"], default="strong_degradation")
    patch.to_csv(OUT / "patch_benchmark/per_patch_metrics_analyzed.csv", index=False)
    score, source = summary(patch, raw), source_summary(patch)
    score["SourceMeanDeltaPSNR"] = source.groupby("Algorithm").MeanDeltaPSNR.mean()
    score["SourceMeanDeltaSSIM"] = source.groupby("Algorithm").MeanDeltaSSIM.mean()
    score.to_csv(OUT / "patch_benchmark/algorithm_summary.csv")
    source.to_csv(OUT / "patch_benchmark/source_summary.csv", index=False)
    failures = patch[patch.DeltaPSNR < -.1].sort_values(["Algorithm","DeltaPSNR"])
    failures.to_csv(OUT / "failure_analysis/failure_cases.csv", index=False)
    failures.groupby("Algorithm").agg(
        Failures=("ID", "size"), MeanDeltaPSNR=("DeltaPSNR", "mean"), MeanDeltaSSIM=("DeltaSSIM", "mean"),
        MeanAttenuation=("MeanAttenuation", "mean"), MeanMaskSuppression=("MaskSuppressionRatio", "mean"),
        MeanClipping=("ClippingRatio", "mean"), MeanColorDeviation=("MeanColorDeviation", "mean"),
    ).to_csv(OUT / "failure_analysis/failure_summary_by_algorithm.csv")
    syn = pd.read_csv(SYN).set_index("Algorithm")
    comparison = score[["MeanDeltaPSNR","MeanDeltaSSIM","DegradedPct","MedianRuntime_ms"]].rename(
        columns={"MeanDeltaPSNR":"RealDeltaPSNR","MeanDeltaSSIM":"RealDeltaSSIM",
                 "DegradedPct":"RealDegradationPct","MedianRuntime_ms":"RealMedianRuntime_ms"})
    comparison = comparison.join(syn[["MeanDeltaPSNR","MeanDeltaSSIM"]].rename(
        columns={"MeanDeltaPSNR":"SyntheticDeltaPSNR","MeanDeltaSSIM":"SyntheticDeltaSSIM"}))
    comparison.to_csv(OUT / "final_report/synthetic_vs_real_comparison.csv")
    ci = bootstrap(patch, "patch")
    times = [runtime(patch, "patch")]
    full = matched = clean = None
    if (OUT / "full_resolution_benchmark/per_image_metrics.csv").exists():
        fr, fq = read("full_resolution_benchmark", "per_image_metrics.csv")
        fq.SourceID = fq.SourceID.map(scenes)
        full = summary(fq, fr)
        full.to_csv(OUT / "full_resolution_benchmark/algorithm_summary.csv")
        times.append(runtime(fq, "full_resolution"))
        relevant = patch.merge(fq[["PairID","Algorithm"]].drop_duplicates(),
                               on=["PairID","Algorithm"], validate="many_to_one")
        matched = relevant.groupby(["Algorithm","PairID"]).DeltaPSNR.mean().groupby(level=0).mean().to_frame("PatchMeanDeltaPSNR")
        matched["FullMeanDeltaPSNR"] = fq.groupby("Algorithm").DeltaPSNR.mean()
        matched.to_csv(OUT / "full_resolution_benchmark/full_vs_patch.csv")
        ci = pd.concat([ci, bootstrap(fq, "full_resolution")], ignore_index=True)
    if (OUT / "clean_preservation/per_patch_metrics.csv").exists():
        _, rows = read("clean_preservation")
        clean = preservation(rows)
        clean.to_csv(OUT / "clean_preservation/clean_preservation_summary.csv")
    pd.concat(times).to_csv(OUT / "runtime/runtime_summary.csv")
    ci.to_csv(OUT / "statistical_analysis/bootstrap_confidence_intervals.csv", index=False)
    plots(patch, score, comparison, matched, clean, source)
    label_panels()
    render_report(score, comparison, ci, full, matched, clean, source, scenes.nunique())


if __name__ == "__main__":
    main()
