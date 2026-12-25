"""Budget-matched seed trials and validation-only global correction scaling."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset import MoireDataset
from evaluate import load_model
from metrics import batch_psnr, batch_ssim
from optimize_hybrid import LOSS_GRID, Study
from phase2_benchmarks import clean_preservation
from phase2_validation import OPT, save_plot, write_report

GAMMAS = (0.0, .25, .5, .75, 1.0)


def scale_correction(fourier, correction, gamma):
    if not 0 <= gamma <= 1:
        raise ValueError("Correction scale must lie in [0, 1].")
    return fourier - gamma * correction


@torch.inference_mode()
def gamma_sweep(paths, device, output):
    output.mkdir(parents=True, exist_ok=True)
    m2, _ = load_model(paths["M2"], device)
    model, _ = load_model(paths[OPT], device)
    rows = []
    for batch in DataLoader(MoireDataset(split="validation"), batch_size=2):
        inputs, clean = batch["corrupted"].to(device), batch["clean"].to(device)
        baseline = m2(inputs)
        raw, details = model(inputs, return_details=True)
        fourier, correction = details["fourier_restored"], details["spatial_residual"]
        if not torch.equal(scale_correction(fourier, correction, 0), baseline):
            raise ValueError("Gamma zero differs from M2 on this batch.")
        if not torch.equal(scale_correction(fourier, correction, 1), raw):
            raise ValueError("Gamma one differs from the original trained hybrid.")
        scores = batch_psnr(baseline, clean).cpu().numpy()
        for gamma in GAMMAS:
            restored = scale_correction(fourier, correction, gamma).clamp(0, 1)
            psnr = batch_psnr(restored, clean).cpu().numpy()
            ssim = batch_ssim(restored, clean)
            mae = (restored-clean).abs().flatten(1).mean(1).cpu().numpy()
            for image_id, source, base, value, structure, absolute in zip(batch["id"], batch["source_id"], scores, psnr, ssim, mae):
                rows.append({"id": image_id, "source_id": source, "gamma": gamma,
                             "psnr": float(value), "ssim": float(structure), "mae": float(absolute),
                             "m2_gain_db": float(value-base)})
    frame = pd.DataFrame(rows)
    frame["degraded"] = frame.m2_gain_db < -.1
    frame.to_csv(output / "correction_scaling_per_image.csv", index=False)
    summary = frame.groupby("gamma").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"),
        mae=("mae", "mean"), m2_gain_db=("m2_gain_db", "mean"), degradation_rate=("degraded", "mean")).reset_index()
    summary.to_csv(output / "correction_scaling_summary.csv", index=False)
    selected = summary.sort_values(["psnr", "degradation_rate", "ssim"], ascending=[False, True, False]).iloc[0]
    write_report(output / "correction_scaling_report.md", "Global correction scaling", [
        "The scales 0, 0.25, 0.5, 0.75 and 1 were measured with the same frozen checkpoint and 240 validation pairs. Gamma 0 matched M2's raw output and gamma 1 the existing M3 V2 raw output exactly on all samples.",
        f"By mean PSNR, gamma {selected.gamma:g} gave {selected.psnr:.5f} dB and {100*selected.degradation_rate:.2f}% degradation vs M2. The scale is global and does not change with the reference of a single image.",
        "This choice was made with validation measurements. No inference was made on the test split.",
    ])
    return summary, selected


def should_extend(trial, control):
    return trial["psnr"] >= control["psnr"] - .10 and trial["degradation_pct"] <= control["degradation_pct"] + 5


def needs_identity_trial(clean):
    paired = clean.pivot(index="source_id", columns="model", values=["mae", "ssim"])
    mae = paired["mae"][OPT] - paired["mae"]["M2"]
    ssim = paired["ssim"][OPT] - paired["ssim"]["M2"]
    return (mae.mean() >= .001 and (mae > 0).sum() >= 7) or (
        ssim.mean() <= -.005 and (ssim < 0).sum() >= 7
    )


def seed_study(device, output, extensions):
    """Use the original seed-42 observations and preserve both budgets for new seeds."""
    output.mkdir(parents=True, exist_ok=True)
    from phase2 import existing
    study = Study(str(device), resume=True)
    pilot_reference = existing("E4").to_dict()
    rows = [(42, 5, pilot_reference), (42, 20, existing("extended").to_dict())]
    pilots = []
    for seed in (123, 2026):
        trial = study.run("seed_experiments", f"seed_{seed}_pilot", LOSS_GRID["E4"], epochs=20,
                          seed=seed, pause_after=5, extra=("--plateau-scheduler", "--patience", "7"))
        rows.append((seed, 5, trial))
        pilots.append((seed, trial))
    for seed, trial in pilots:
        if extensions and should_extend(trial, pilot_reference):
            complete = study.run("seed_experiments", f"seed_{seed}_extended", LOSS_GRID["E4"], epochs=20,
                                 seed=seed, resume_run=trial["run"],
                                 extra=("--plateau-scheduler", "--patience", "7"))
            rows.append((seed, 20, complete))
    checkpoints = {f"Seed {seed}, budget {budget}": Path(row["checkpoint"]) for seed, budget, row in rows}
    _, clean = clean_preservation(checkpoints, device, output / "clean", panels=False)
    data = []
    for seed, budget, row in rows:
        label = f"Seed {seed}, budget {budget}"
        metrics = clean.loc[label]
        data.append({
            "seed": seed, "epoch_budget": budget, "completed_epochs": row["epochs"],
            "best_epoch": row["best_trained_epoch"], "psnr": row["psnr"], "ssim": row["ssim"],
            "m2_gain_db": row["psnr"] - row["initial_psnr"], "degradation_pct": row["degradation_pct"],
            "training_seconds": row["runtime_seconds"], "clean_mae": metrics.mae,
            "clean_mse": metrics.mse, "clean_psnr": metrics.psnr, "clean_ssim": metrics.ssim,
            "checkpoint": row["checkpoint"], "run": row["run"],
        })
    frame = pd.DataFrame(data).sort_values(["epoch_budget", "seed"])
    frame.to_csv(output / "seed_experiments.csv", index=False)
    columns = ["psnr", "ssim", "m2_gain_db", "degradation_pct", "training_seconds",
               "clean_mae", "clean_mse", "clean_psnr", "clean_ssim"]
    statistics = frame.groupby("epoch_budget")[columns].agg(["mean", "std", "min", "max"])
    statistics.columns = ["_".join(col) for col in statistics.columns]
    statistics["seeds"] = frame.groupby("epoch_budget").seed.nunique()
    statistics.to_csv(output / "seed_aggregate_statistics.csv")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, field, label in zip(axes, ("psnr", "degradation_pct"), ("Best trained PSNR", "M2 degradation (%)")):
        frame.pivot(index="seed", columns="epoch_budget", values=field).plot.bar(ax=axis, rot=0)
        axis.set_ylabel(label)
        axis.legend(title="Epoch budget")
    save_plot(figure, output / "seed_performance_comparison.png")
    write_report(output / "reproducibility_report.md", "Seeds and reproducibility", [
        "Seed 42 was taken from the old E4 5- and 20-epoch measurements. The two old runs gave the same quality metrics in the first 5 epochs and the LR did not change. The 123 and 2026 pilots kept the long E4 settings apart from the seed. Between the two stages, the model, Adam, scheduler and RNG states were loaded from the epoch snapshot.",
        "The extension criterion was being at most 0.10 dB below the 5-epoch seed 42 PSNR and at most 5 percentage points above its degradation. The summaries group seeds with the same budget separately. The standard deviation is the sample standard deviation.",
        *[f"{budget}-epoch group: {int(value.seeds)} seeds, mean PSNR {value.psnr_mean:.5f} dB, standard deviation {value.psnr_std:.5f} dB, range [{value.psnr_min:.5f}, {value.psnr_max:.5f}] dB." for budget, value in statistics.iterrows()],
        "The quality and clean-image metrics belong to the validation sources. They do not provide an independent generalisation measurement for new scenes.",
    ])
    return frame
