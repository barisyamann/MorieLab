"""Summarize paired validation results and render failure diagnostics."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dataset import MoireDataset
from device import get_device
from evaluate import BASELINES, OUTPUT, load_model


def save(figure, folder, name):
    figure.savefig(folder / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(figure)


def charts(frame, folder):
    hybrid = frame[frame.model.str.startswith("M3")]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8))
    for label, rows in hybrid.groupby("model"):
        gain = rows.hybrid_gain_over_m2
        axes[0, 0].scatter(rows.m2_psnr, rows.output_psnr, s=8, alpha=.5, label=label)
        axes[0, 1].hist(gain, bins=np.linspace(gain.min(), gain.max(), 24), histtype="step", label=label)
        axes[0, 2].plot(np.sort(gain), np.arange(1, len(gain) + 1) / len(gain), label=label)
        axes[1, 0].scatter(rows.mean_correction, gain, s=8, alpha=.5, label=label)
        if rows.gate_mean.notna().any():
            axes[1, 1].scatter(rows.gate_mean, gain, s=8, alpha=.5, label=label)
        axes[1, 2].axhline(0, color="gray", linewidth=.5)
    axes[1, 2].remove()
    axes[0, 0].plot([15, 65], [15, 65], color="gray", linewidth=.7)
    for axis, title, x, y in zip(
        axes.flat,
        ("Paired PSNR", "Gain histogram", "Empirical cumulative distribution", "Correction vs gain", "Gate vs gain"),
        ("M2 PSNR (dB)", "Gain (dB)", "Gain (dB)", "Mean correction", "Mean gate"),
        ("Hybrid PSNR (dB)", "Images", "Fraction of images", "Gain (dB)", "Gain (dB)"),
    ):
        axis.set(title=title, xlabel=x, ylabel=y)
        axis.legend(fontsize=7)
    figure.tight_layout()
    save(figure, folder, "paired_diagnostics")

    for metric, ylabel in (("output_psnr", "Mean PSNR (dB)"), ("output_ssim", "Mean SSIM")):
        figure, axis = plt.subplots(figsize=(9, 4))
        frame.groupby("model", sort=False)[metric].mean().plot.bar(ax=axis, rot=19)
        axis.set_ylabel(ylabel)
        save(figure, folder, metric)
    for field in ("moire_type", "severity", "source_id"):
        figure, axis = plt.subplots(figsize=(11, 4))
        hybrid.groupby([field, "model"]).hybrid_gain_over_m2.mean().unstack().plot.bar(ax=axis, rot=25)
        axis.set_ylabel("Mean paired gain over M2 (dB)")
        axis.axhline(0, linewidth=.7, color="black")
        save(figure, folder, field)


@torch.inference_mode()
def panels(frame, folder, device):
    dataset = MoireDataset(split="validation")
    indices = {image_id: i for i, image_id in enumerate(dataset.metadata.ID)}
    labels = ("M2 Final", "M3 V1 Last", "M3 V2 Best Trained", "M3 V2 Last")
    models = {label: load_model(BASELINES[label], device)[0] for label in labels}
    pairs = frame[frame.model.str.startswith("M3")]
    best = pairs.sort_values("hybrid_gain_over_m2", ascending=False).drop_duplicates("id").head(10)
    worst = pairs.sort_values("hybrid_gain_over_m2").drop_duplicates("id").head(10)
    pd.concat([best.assign(rank_group="best"), worst.assign(rank_group="worst")]).to_csv(
        folder / "panel_selection.csv", index=False
    )
    for group, selection in (("best", best), ("worst", worst)):
        for rank, row in enumerate(selection.itertuples(), 1):
            sample = dataset[indices[row.id]]
            x = sample["corrupted"].unsqueeze(0).to(device)
            clean = sample["clean"]
            outputs = {label: model(x, return_details=True) for label, model in models.items()}
            output, details = outputs[row.model]
            v2_label = row.model if row.model.startswith("M3 V2") else "M3 V2 Best Trained"
            _, v2_details = outputs[v2_label]
            def rgb(tensor):
                return tensor.detach().cpu().squeeze(0).clamp(0, 1).permute(1, 2, 0)
            mask = torch.roll(details["mask"][0].mean(0), shifts=(128, 128), dims=(0, 1)).cpu()
            correction = details["spatial_residual"][0].abs().mean(0).cpu()
            gate = v2_details["gate"][0].mean(0).cpu()
            error = (output[0].cpu().clamp(0, 1) - clean).abs().mean(0)
            images = [rgb(clean), rgb(x), rgb(outputs[labels[0]][0]), rgb(outputs[labels[1]][0]),
                      rgb(outputs[v2_label][0]), mask, correction, gate, error]
            titles = ["Clean", "Corrupted", "M2", "M3 V1 last", v2_label, "Fourier mask",
                      "Spatial correction", f"Gate ({v2_label})", "Absolute error"]
            figure, axes = plt.subplots(3, 3, figsize=(8, 8))
            for axis, img, title in zip(axes.flat, images, titles):
                axis.imshow(img, cmap="magma", vmin=0, vmax=1 if img is gate or img is mask else None)
                axis.set_title(title, fontsize=8)
                axis.axis("off")
            figure.suptitle(f"{row.id} · {row.moire_type} · {row.severity} · {row.model} · {row.hybrid_gain_over_m2:+.2f} dB")
            save(figure, folder, f"{group}_{rank:02d}_{row.id}")


def report(frame, out):
    hybrid = frame[frame.model.str.startswith("M3")]
    m2 = frame[frame.model == "M2 Final"]
    m2_raw_psnr = -10 * np.log10(m2.raw_output_mse.clip(lower=1e-12)).mean()
    text = [
        "# Paired failure analysis", "",
        "Evaluation uses all 240 unaugmented Synthetic V3 validation images.",
        "Every gain subtracts the M2 score for the same image ID.",
        "Gate correlation uses channel-mean gate and channel-mean absolute input error over pixels. Saturation means gate ≤0.05 or ≥0.95.",
        "Arithmetic MSE weights large errors more heavily while mean PSNR is proportional to negative mean log MSE.",
        "",
    ]
    for label, rows in hybrid.groupby("model", sort=False):
        gain = rows.hybrid_gain_over_m2
        by_type = rows.groupby("moire_type").hybrid_gain_over_m2.mean().sort_values()
        by_source = rows.groupby("source_id").hybrid_gain_over_m2.mean().sort_values()
        high_psnr = rows[rows.m2_psnr >= m2.output_psnr.quantile(.75)]
        mild = rows[rows.severity == "mild"]
        raw_psnr = -10 * np.log10(rows.raw_output_mse.clip(lower=1e-12)).mean()
        raw_gain = raw_psnr - m2_raw_psnr
        text.extend([
            f"## {label}", "",
            f"- Paired mean {gain.mean():+.4f} dB. Degraded below −0.1 dB on {(gain < -.1).sum()}/{len(rows)} images.",
            f"- Moiré types (mean dB gain) {', '.join(f'{key} {value:+.3f}' for key, value in by_type.items())}.",
            f"- Mild cases degraded on {(mild.hybrid_gain_over_m2 < -.1).sum()}/{len(mild)} images.",
            f"- In the highest M2 PSNR quartile, mean gain was {high_psnr.hybrid_gain_over_m2.mean():+.3f} dB and {(high_psnr.hybrid_gain_over_m2 < -.1).sum()}/{len(high_psnr)} images degraded.",
            f"- SSIM increased on {(rows.hybrid_ssim_gain_over_m2 > 0).sum()} images. Largest gains came from {', '.join(rows.nlargest(5, 'hybrid_ssim_gain_over_m2').id)}.",
            f"- Mean clipped MSE {rows.output_mse.mean():.7f} versus M2 {m2.output_mse.mean():.7f}. Mean log10 MSE {rows.log10_mse.mean():.5f} versus M2 {m2.log10_mse.mean():.5f}.",
            f"- Correction magnitude versus PSNR gain Pearson r = {rows.mean_correction.corr(gain):+.3f}.",
            f"- Source mean gain ranged from {by_source.index[0]} ({by_source.iloc[0]:+.3f} dB) to {by_source.index[-1]} ({by_source.iloc[-1]:+.3f} dB).",
            f"- Mean PSNR gain before clipping was {raw_gain:+.4f} dB and after clipping was {gain.mean():+.4f} dB.",
            f"- Mean MSE removed by clipping was {(rows.raw_output_mse - rows.output_mse).mean():.8f}; M2 { (m2.raw_output_mse - m2.output_mse).mean():.8f}.",
        ])
        if rows.gate_mean.notna().any():
            text.append(f"- Mean per-image spatial gate/error correlation {rows.gate_input_error_correlation.mean():+.3f}. Mean gate versus PSNR gain Pearson r = {rows.gate_mean.corr(gain):+.3f}.")
        counts = rows.paired_category.value_counts()
        text.append("- Paired categories " + ", ".join(f"{name} {count}" for name, count in counts.items()) + ".")
        text.append("")
    out.write_text("\n".join(text) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    frame = pd.read_csv(OUTPUT / "baseline_analysis/per_image_metrics.csv", dtype={"id": str})
    folder = OUTPUT / "failure_analysis"
    folder.mkdir(exist_ok=False)
    report(frame, folder / "analysis_report.md")
    figures = OUTPUT / "visualizations"
    figures.mkdir(exist_ok=False)
    charts(frame, figures)
    panels(frame, figures, get_device(args.device))


if __name__ == "__main__":
    main()
