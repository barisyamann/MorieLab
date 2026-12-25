"""Paired validation analysis beyond the preserved Phase 1 baseline."""
import itertools
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dataset import MoireDataset
from evaluate import OUTPUT, evaluate, load_model

OPT = "M3 V2 Optimized"
BASELINE_LABELS = {
    "Identity": "Identity", "M1 Final": "M1", "M2 Final": "M2",
    "M3 V1 Last": "M3 V1 Last", "M3 V2 Best Trained": "M3 V2 Original",
}


def cached_baseline():
    path = OUTPUT / "baseline_analysis/per_image_metrics.csv"
    return pd.read_csv(path, dtype={"id": str})


def load_csv(path):
    return pd.read_csv(path, dtype={"id": str})


def save_plot(figure, path):
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def write_report(path, title, paragraphs):
    path.write_text(f"# {title}\n\n" + "\n\n".join(paragraphs) + "\n")


def group_metrics(frame, groups):
    return frame.groupby(groups, sort=False).agg(
        samples=("id", "size"), mean_psnr=("output_psnr", "mean"),
        median_psnr=("output_psnr", "median"), mean_delta_psnr=("delta_psnr", "mean"),
        ssim=("output_ssim", "mean"), mae=("mae", "mean"), mse=("output_mse", "mean"),
        gain_over_m2=("hybrid_gain_over_m2", "mean"), degradation_rate=("m2_degraded", "mean"),
        worst_psnr=("output_psnr", "min"), best_psnr=("output_psnr", "max"),
        worst_gain_db=("hybrid_gain_over_m2", "min"), best_gain_db=("hybrid_gain_over_m2", "max"),
        worst_example=("hybrid_gain_over_m2", lambda values: frame.loc[values.idxmin(), "id"]),
        best_example=("hybrid_gain_over_m2", lambda values: frame.loc[values.idxmax(), "id"]),
    ).reset_index()


def source_bootstrap(source_deltas, seed=20261213, iterations=10000):
    values = np.asarray(source_deltas, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("Expected one finite delta per independent source.")
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), size=(iterations, len(values)))].mean(axis=1)
    signs = np.asarray(tuple(itertools.product((-1, 1), repeat=len(values))))
    null = np.mean(signs * values, axis=1)
    return {
        "mean": values.mean(), "ci_2_5": np.quantile(samples, 0.025),
        "ci_97_5": np.quantile(samples, 0.975),
        "paired_sign_flip_p": (np.abs(null) >= abs(values.mean()) - 1e-12).mean(),
        "sources": len(values), "bootstrap_iterations": iterations, "seed": seed,
    }


def source_analysis(frame, output):
    reference = frame.query("model == 'M2'").set_index("id")
    hybrid = frame[frame.model == OPT].copy()
    hybrid["baseline_ssim"] = hybrid.id.map(reference.output_ssim)
    assert not hybrid.baseline_ssim.isna().any()
    result = hybrid.groupby("source_id").agg(
        n=("id", "size"), m2_psnr=("m2_psnr", "mean"), hybrid_psnr=("output_psnr", "mean"),
        psnr_gain_db=("hybrid_gain_over_m2", "mean"), ssim_gain=("hybrid_ssim_gain_over_m2", "mean"),
        degradation_rate=("m2_degraded", "mean"),
    )
    result = result.join(pd.crosstab(hybrid.source_id, hybrid.moire_type).add_prefix("type_"))
    if len(result) != 10 or result.n.nunique() != 1:
        raise ValueError("The source bootstrap assumes the balanced Synthetic V3 validation split.")
    result.to_csv(output / "source_level_comparison.csv")
    intervals = pd.DataFrame([{"metric": metric, **source_bootstrap(result[metric].to_numpy())}
                              for metric in ("psnr_gain_db", "ssim_gain")])
    intervals.to_csv(output / "bootstrap_confidence_intervals.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, row in zip(axes, intervals.itertuples()):
        axis.bar(result.index, result[row.metric])
        axis.axhline(0, color="black", linewidth=.7)
        axis.axhline(row.mean, linestyle="--", color="tab:red", label="Source mean")
        axis.tick_params(axis="x", rotation=58)
        axis.set_ylabel(row.metric)
        axis.legend()
    save_plot(figure, output / "source_gain_distribution.png")
    psnr, ssim = tuple(intervals.itertuples())
    write_report(output / "statistical_analysis.md", "Source-level paired analysis", [
        "The 240 validation pairs belong to 10 independent sources of 24 pairs each. Pairs from the same source were resampled as blocks 10,000 times. 95% percentile intervals and two-sided paired sign-flip p-values over 1,024 sign patterns are reported. The second method assumes that the source differences are consistent with sign changes around zero.",
        f"PSNR difference {psnr.mean:+.6f} dB, 95% CI [{psnr.ci_2_5:+.6f}, {psnr.ci_97_5:+.6f}], p={psnr.paired_sign_flip_p:.5f}. SSIM difference {ssim.mean:+.6f}, 95% CI [{ssim.ci_2_5:+.6f}, {ssim.ci_97_5:+.6f}], p={ssim.paired_sign_flip_p:.5f}.",
        f"The mean PSNR gain is positive on {(result.psnr_gain_db > 0).sum()}/10 sources. Lowest source gain {result.psnr_gain_db.min():+.4f} dB, highest {result.psnr_gain_db.max():+.4f} dB.",
        "These are validation sources that were already used for model and setting selection. Since only 10 independent sources are used, the intervals and p-values are exploratory.",
    ])
    return result, intervals


@torch.inference_mode()
def failure_panels(paths, rows, device, output):
    dataset = MoireDataset(split="validation")
    index = {image_id: i for i, image_id in enumerate(dataset.metadata.ID)}
    model, _ = load_model(paths[OPT], device)
    panels = output / "remaining_failure_panels"
    panels.mkdir(exist_ok=True)
    for row in rows.itertuples():
        sample = dataset[index[row.id]]
        x = sample["corrupted"][None].to(device)
        clean = sample["clean"]
        restored, details = model(x, return_details=True)
        def rgb(tensor):
            return tensor.cpu().squeeze(0).clamp(0, 1).permute(1, 2, 0)
        fourier = details["fourier_restored"][0].cpu().clamp(0, 1)
        hybrid = restored[0].cpu().clamp(0, 1)
        pre = (fourier - clean).abs().mean(0)
        post = (hybrid - clean).abs().mean(0)
        limit = max(pre.max().item(), post.max().item(), 1e-8)
        entries = [
            (rgb(clean), "Clean", None), (rgb(x), "Input", None),
            (rgb(fourier), "M2", None), (rgb(hybrid), "M3 V2", None),
            (pre, "M2 absolute error", limit), (post, "M3 absolute error", limit),
            (details["spatial_residual"][0].abs().mean(0).cpu(), "Correction magnitude", None),
            (details["gate"][0].mean(0).cpu(), "Gate", 1.0),
        ]
        figure, axes = plt.subplots(2, 4, figsize=(11, 5.5))
        for axis, (image, name, vmax) in zip(axes.flat, entries):
            axis.imshow(image, cmap="magma", vmin=0, vmax=vmax)
            axis.set_title(name)
            axis.axis("off")
        figure.suptitle(f"{row.id} · {row.moire_type} · {row.severity} · {row.hybrid_gain_over_m2:+.2f} dB")
        save_plot(figure, panels / f"{row.id}.png")


def run_validation(paths, device, output):
    output.mkdir(parents=True, exist_ok=True)
    baseline = cached_baseline()
    evaluated = output / "new_checkpoints"
    if not (evaluated / "evaluation.json").is_file():
        if evaluated.exists():
            evaluated.rename(output / ("interrupted_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
        evaluate({name: paths[name] for name in (OPT, "M3 V2 Joint", "M3 V3 Pilot")},
                 evaluated, device, reference=baseline[baseline.model == "M2 Final"])
    historical = baseline[baseline.model.isin(BASELINE_LABELS)].copy()
    historical.model = historical.model.map(BASELINE_LABELS)
    frame = pd.concat([historical, load_csv(evaluated / "per_image_metrics.csv")], ignore_index=True)
    assert frame.groupby("model").id.nunique().eq(240).all() and not frame.duplicated(["model", "id"]).any()
    frame.to_csv(output / "final_per_image_metrics.csv", index=False)
    for field, filename in (("moire_type", "final_moire_type_summary"), ("severity", "final_severity_summary")):
        grouped = group_metrics(frame, ["model", field])
        grouped.to_csv(output / f"{filename}.csv", index=False)
        figure, axis = plt.subplots(figsize=(11, 4))
        grouped.pivot(index=field, columns="model", values="mean_psnr").plot.bar(ax=axis, rot=18)
        axis.set_ylabel("Mean PSNR (dB)")
        axis.legend(fontsize=7, ncol=2)
        save_plot(figure, output / f"{filename}.png")
    new = frame[frame.model == OPT]
    failures = new[new.m2_degraded].sort_values("hybrid_gain_over_m2")
    failures.to_csv(output / "remaining_failure_cases.csv", index=False)
    gates = frame[frame.gate_fourier_error_correlation.notna() & frame.model.ne("M3 V2 Joint")].copy()
    gates.to_csv(output / "gate_residual_analysis.csv", columns=[
        "id", "source_id", "model", "moire_type", "severity", "gate_mean", "gate_std",
        "gate_input_error_correlation", "gate_fourier_error_correlation", "hybrid_gain_over_m2",
    ], index=False)
    reference = frame.query("model == 'M2'").set_index("id")
    quartile = reference.output_psnr.quantile(.75)
    by_type = failures.groupby("moire_type").size()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, name in zip(axes, ("gate_input_error_correlation", "gate_fourier_error_correlation")):
        for label, group in gates.groupby("model"):
            axis.scatter(group[name], group.hybrid_gain_over_m2, s=9, alpha=.5, label=label)
        axis.set(xlabel=name, ylabel="Paired PSNR gain (dB)")
        axis.legend(fontsize=7)
    save_plot(figure, output / "gate_residual_relationship.png")
    failure_panels(paths, failures, device, output)
    write_report(output / "remaining_failure_report.md", "Moiré subgroups and remaining failures", [
        f"The optimised frozen checkpoint is more than 0.1 dB behind M2 on {len(failures)} images. {int((failures.m2_psnr >= quartile).sum())} of them are in the top quartile of the M2 PSNR ranking. Type distribution: " + ", ".join(f"{key} {value}" for key, value in by_type.items()) + ".",
        f"On the failing samples, the mean M2 PSNR is {failures.m2_psnr.mean():.3f} dB and the mean hybrid difference {failures.hybrid_gain_over_m2.mean():+.3f} dB. Whether the clipped MSE increased, and the size of the correction, are given per sample in the CSV. The panels show the input, the reference, both models and error maps on a shared scale.",
        f"On the regressing samples, the mean square of the applied correction is {failures.correction_energy.mean():.8f}. Twice the inner product with the remaining M2 error, without alignment, is {failures.correction_alignment.mean():.8f}. The difference of the two terms gives the realised MSE increase. On average {100*failures.worsened_pixel_fraction.mean():.2f}% of channel-pixel values moved away from the clean reference.",
        f"For the optimised V2, the mean Pearson correlation between the channel-averaged gate and the pixel-level input error is {new.gate_input_error_correlation.mean():+.4f}. Correlation with M2's remaining absolute restoration error: {new.gate_fourier_error_correlation.mean():+.4f}. Correlation between the gate mean and the image-level PSNR gain: {new.gate_mean.corr(new.hybrid_gain_over_m2):+.4f}. Since the joint model's Fourier branch changes, its Fourier error was not grouped as M2 error.",
        "The correlations and panels are observations showing where the correction is effective. The gate value on its own was not used as an error probability or a calibrated confidence score.",
    ])
    source_analysis(frame, output)
    return frame
