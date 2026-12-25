"""Phase 2 on Synthetic V3 validation. See outputs/hybrid_optimization/phase2/."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from dataset import validate_source_splits
from device import get_device
from evaluate import BASELINES, OUTPUT, load_model
from optimize_hybrid import LOSS_GRID, Study, read_json

PHASE = OUTPUT / "phase2"
INDEX = OUTPUT / "experiment_summary.csv"
ABLATIONS = (
    ("A0", "control", (), None),
    ("A1", "without_residual_guidance", ("--no-residual-guidance",), None),
    ("A2", "without_adaptive_gate", ("--no-adaptive-gate",), None),
    ("A3", "without_dilation", ("--no-dilation",), None),
    ("A4", "without_learned_fusion", ("--no-learned-fusion",), None),
    ("A5", "without_correction_regularization", (), 4),
    ("A6", "without_log_mse", (), 2),
    ("A7", "without_preservation", (), 3),
)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def records():
    return pd.read_csv(INDEX).query("status == 'measured'")


def existing(experiment):
    return records().query("experiment == @experiment").iloc[-1]


def model_paths():
    return {
        "M1": BASELINES["M1 Final"], "M2": BASELINES["M2 Final"],
        "M3 V1 Last": BASELINES["M3 V1 Last"], "M3 V2 Original": BASELINES["M3 V2 Best Trained"],
        "M3 V2 Optimized": Path(existing("extended").checkpoint),
        "M3 V2 Joint": Path(existing("joint_pilot").checkpoint),
        "M3 V3 Pilot": Path(existing("confidence_gate").checkpoint),
    }


def verify_references():
    root = OUTPUT.parents[1]
    manifest = (OUTPUT / "audit/reference_sha256.txt").read_text().splitlines()
    assert len(manifest) == 79
    for line in manifest:
        expected, relative = line.split("  ", 1)
        if digest(root / relative) != expected:
            raise ValueError(f"Reference changed: {relative}")
    return len(manifest)


def audit():
    PHASE.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(INDEX)
    interrupted = frame.experiment.eq("without_residual_guidance") & frame.status.eq("failed")
    for row in frame.loc[interrupted].itertuples():
        if "KeyboardInterrupt" not in (Path(row.run) / "training.log").read_text():
            raise ValueError(f"Interruption not confirmed for {row.run}")
    if interrupted.any():
        frame.loc[interrupted, "status"] = "interrupted"
        tmp = INDEX.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(INDEX)
    checkpoints = []
    paths = {*model_paths().values(), *(Path(path) for path in frame.query("status == 'measured'").checkpoint)}
    for path in sorted(paths):
        model, epoch = load_model(path, torch.device("cpu"))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        disk = read_json(path.parents[1] / "config.json")
        if checkpoint["config"] != disk:
            raise ValueError(f"Checkpoint configuration mismatch: {path}")
        checkpoints.append({"path": str(path), "epoch": epoch, "sha256": digest(path),
                            "parameters": sum(p.numel() for p in model.parameters())})
    (PHASE / "verification.json").write_text(json.dumps({
        "references_matched": verify_references(), "split": validate_source_splits(),
        "checkpoints": checkpoints, "experiment_status": frame.status.value_counts().to_dict(),
    }, indent=2) + "\n")


def ablate(device):
    study = Study(str(device), resume=True)
    for _, label, flags, index in ABLATIONS:
        weights = tuple(0.0 if i == index else weight for i, weight in enumerate(LOSS_GRID["E4"]))
        study.run("architecture_ablation", label, weights, epochs=2, extra=flags)


def ablation_summary(device, output):
    from phase2_validation import save_plot, write_report
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for code, label, _, _ in ABLATIONS:
        experiment = existing(label)
        run = Path(experiment.run)
        summary = read_json(run / "results/training_summary.json")
        best = summary["best_trained_metrics"]
        history = pd.read_csv(run / "results/training_history.csv")
        selected = history[history.epoch == best["epoch"]].iloc[0]
        rows.append({
            "code": code, "experiment": label, "epochs": int(experiment.epochs), "best_epoch": best["epoch"],
            "psnr": best["output_psnr"], "ssim": best["output_ssim"], "mae": best["mae"],
            "mse": best["output_mse"], "m2_gain_db": best["output_psnr"] - experiment.initial_psnr,
            "m2_degradation_pct": best["m2_degradation_pct"],
            "parameters": summary["parameters"], "trainable_parameters": summary["trainable_parameters"],
            "training_seconds": experiment.runtime_seconds, "mean_correction": best["mean_correction"],
            "gate_mean": best.get("gate_mean", selected.get("gate_mean")),
            "gate_std": best.get("gate_std", selected.get("gate_std")),
            "gate_saturation": best.get("gate_saturation", selected.get("gate_saturation")),
            "checkpoint": experiment.checkpoint,
        })
    frame = pd.DataFrame(rows)
    control = frame.iloc[0]
    frame["psnr_vs_a0_db"] = frame.psnr - control.psnr
    frame["degradation_vs_a0_points"] = frame.m2_degradation_pct - control.m2_degradation_pct
    frame.to_csv(output / "architecture_ablation_summary.csv", index=False)
    shortlist = frame.iloc[1:5].copy()
    shortlist = shortlist[(shortlist.psnr_vs_a0_db.abs() >= .05) |
                          (shortlist.degradation_vs_a0_points.abs() >= 5.0)]
    shortlist = shortlist.assign(priority=shortlist.psnr_vs_a0_db.abs()).nlargest(2, "priority")
    follow_up = []
    for candidate in shortlist.itertuples():
        _, label, flags, _ = next(item for item in ABLATIONS if item[0] == candidate.code)
        study = Study(str(device), resume=True)
        follow_up.append(study.run("architecture_ablation_followup", label, LOSS_GRID["E4"],
                                   epochs=5, extra=flags))
    if follow_up:
        pd.DataFrame([existing("E4").to_dict(), *follow_up]).to_csv(
            output / "five_epoch_followup.csv", index=False
        )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(frame.code, frame.psnr_vs_a0_db)
    axes[0].set_ylabel("PSNR change from A0 (dB)")
    axes[1].bar(frame.code, frame.m2_degradation_pct)
    axes[1].set_ylabel("Degraded vs M2 (%)")
    save_plot(figure, output / "architecture_ablation_comparison.png")
    joint = existing("joint_pilot")
    write_report(output / "architecture_ablation_report.md", "M3 V2 architecture and loss ablation", [
        "Each A0–A7 run uses the M2 initialisation, seed 42, batch 2, LR 1e-4, the same data and two epochs. One component was switched off at a time. A0 was taken from the archive. Because the first epoch of the old A1 was interrupted, a separate two-epoch record was used. The older five-epoch loss experiments had a different budget or weights.",
        "With the gate off, the constant sigmoid(-1) was used and the max correction was left at 0.1, so the initial effective correction scale is the same. Since the learned gate changes over time, the table gives the realised gate and correction statistics separately. With dilation off, the three convolutions used dilation 1. Instead of fusion, the mean of the three branches was taken. Unused gate and fusion weights stayed in the model to keep the checkpoint format, but the number of trainable parameters dropped.",
        *[f"{row.code} {row.experiment} {row.psnr:.5f} dB, difference to A0 {row.psnr_vs_a0_db:+.5f} dB, degradation vs M2 {row.m2_degradation_pct:.2f}%. Parameters: {row.parameters} total and {row.trainable_parameters} trainable." for row in frame.itertuples()],
        f"The five-epoch follow-up threshold for A1–A4 was |PSNR difference| ≥ 0.05 dB or |degradation difference| ≥ 5 percentage points. Number of candidates followed up: {len(follow_up)}. Two-epoch results show early training behaviour.",
        f"The existing joint pilot gave {joint.psnr:.4f} dB and {joint.degradation_pct:.2f}% degradation. Because it used a pretrained spatial branch at the start and separate Fourier/spatial learning rates, it was not included in the same controlled architecture ablation as A0–A7.",
    ])
    return frame


def p0(device):
    from phase2_benchmarks import clean_preservation, fft_benchmark, runtime_benchmark
    from phase2_validation import load_csv, run_validation

    ablate(device)
    ablation_summary(device, PHASE / "ablation")
    paths = model_paths()
    validation_dir = PHASE / "validation"
    if (validation_dir / "statistical_analysis.md").exists():
        validation = load_csv(validation_dir / "final_per_image_metrics.csv")
    else:
        validation = run_validation(paths, device, validation_dir)
    clean_dir = PHASE / "clean"
    if not (clean_dir / "clean_preservation_report.md").exists():
        clean_preservation(paths, device, clean_dir)
    runtime_dir = PHASE / "runtime"
    if not (runtime_dir / "runtime_report.md").exists():
        runtime_benchmark(paths, device, runtime_dir, validation)
    fft_dir = PHASE / "fft"
    if not (fft_dir / "fft_benchmark_report.md").exists():
        fft_benchmark(device, fft_dir)


def p1(device):
    from phase2_benchmarks import clean_preservation
    from phase2_optimization import gamma_sweep, needs_identity_trial, seed_study
    from phase2_validation import OPT, cached_baseline, write_report
    from evaluate import evaluate

    seed_study(device, PHASE / "seeds", extensions=True)
    paths = model_paths()
    folder = PHASE / "optimization"
    scaling = folder / "correction_scaling_summary.csv"
    if not scaling.exists():
        gamma_sweep(paths, device, folder)
    clean = pd.read_csv(PHASE / "clean/clean_preservation_per_image.csv")
    triggered = needs_identity_trial(clean)
    paragraphs = [
        "The identity-training threshold was set as a mean MAE increase of +0.001 with an increase on at least 7 of the 10 sources, or an SSIM drop of −0.005 with a decrease on at least 7 sources.",
        "The global scales were measured on the existing frozen checkpoint before training.",
    ]
    if triggered:
        study = Study(str(device), resume=True)
        candidates = {}
        for weight in (.05, .10):
            label = f"identity_{weight:g}"
            trial = study.run("phase2_identity", label, LOSS_GRID["E4"], epochs=5,
                              extra=("--identity-weight", str(weight)))
            candidates[f"M3 V2 {label}"] = Path(trial["checkpoint"])
        clean_preservation({"M2": paths["M2"], OPT: paths[OPT], **candidates}, device,
                           folder / "identity_clean", panels=False)
        reference = cached_baseline().query("model == 'M2 Final'")
        evaluated = folder / "identity_validation"
        if not (evaluated / "evaluation.json").exists():
            evaluate(candidates, evaluated, device, reference=reference)
        paragraphs.append("The clean-image preservation threshold was met. Two 5-epoch identity pilots and the preservation comparison were recorded.")
    else:
        paragraphs.append("Compared with M2, the clean-image preservation threshold was not exceeded. No new identity-weight training was needed.")
    paragraphs.append("The joint and V3 outputs were kept as references at this stage. No additional search was done over the loss or architecture.")
    write_report(folder / "optimization_decision.md", "Limited optimisation decision", paragraphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "ablate", "p0", "p1", "final"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.stage == "audit":
        audit()
    elif args.stage == "ablate":
        ablate(get_device(args.device))
    elif args.stage == "p0":
        p0(get_device(args.device))
    elif args.stage == "p1":
        p1(get_device(args.device))
    elif args.stage == "final":
        from phase2_finalization import finalize
        finalize(get_device(args.device))


if __name__ == "__main__":
    main()
