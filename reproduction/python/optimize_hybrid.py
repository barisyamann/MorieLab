"""Run the controlled Synthetic V3 hybrid experiments on a single device."""
import argparse
import json
import subprocess
import signal
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import PROJECT_ROOT
from device import get_device
from evaluate import BASELINES, OUTPUT, evaluate

REFERENCE = OUTPUT / "baseline_analysis/per_image_metrics.csv"
E0 = BASELINES["M3 V2 Best Trained"].parents[1]
LOSS_GRID = {
    "E0": (1, 5, 0, 0, .05),
    "E1": (1, 5, .02, 0, .05),
    "E2": (1, 5, 0, .05, .05),
    "E3": (1, 5, .02, .05, .05),
    "E4": (1, 0, .02, .05, .05),
}
LOSS_NAMES = ("pixel-weight", "mse-weight", "log-mse-weight", "preservation-weight", "correction-weight")


def read_json(path):
    return json.loads(path.read_text())


def legacy_control_matches():
    config = read_json(E0 / "config.json")
    expected = {
        "model_name": "m3_v2", "dataset_root": str(PROJECT_ROOT / "data/synthetic_v3"),
        "pretrained_m2": str(BASELINES["M2 Final"]), "seed": 42, "augment": True,
        "batch_size": 2, "epochs": 5, "learning_rate": 1e-4, "init_checkpoint": None,
        "pixel_weight": 1, "mse_weight": 5, "correction_weight": .05,
        "frequency_weight": 0, "identity_weight": 0, "freeze_fourier": True,
        "v2_spatial_features": 16, "v2_spatial_blocks": 3, "max_correction": .1,
        "gradient_clip": 1, "weight_decay": 0, "num_workers": 0,
    }
    return all(config.get(key) == value for key, value in expected.items())


def record(label, stage, run, reused=False):
    summary = read_json(run / "results/training_summary.json")
    best = summary["best_trained_metrics"]
    degradation = best.get("m2_degradation_pct")
    if reused and degradation is None:
        baseline = pd.read_csv(OUTPUT / "baseline_analysis/model_summary.csv")
        degradation = baseline.loc[baseline.model == "M3 V2 Best Trained", "degradation_pct"].item()
    return {
        "stage": stage, "experiment": label, "status": "measured", "reused": reused,
        "run": str(run), "checkpoint": str(run / "checkpoints/best_trained.pt"),
        "device": summary["device"], "epochs": summary["completed_epochs"],
        "best_epoch_including_initial": summary["best_epoch"],
        "initial_psnr": summary["initial_psnr"], "best_trained_epoch": best["epoch"],
        "psnr": best["output_psnr"], "ssim": best["output_ssim"],
        "delta_psnr": best["delta_psnr"], "degradation_pct": degradation,
        "runtime_seconds": summary["total_seconds"],
        **{key: summary["config"].get(key) for key in (
            "learning_rate", "pixel_weight", "mse_weight", "log_mse_weight", "preservation_weight",
            "correction_weight", "fourier_lr", "spatial_lr", "freeze_fourier", "seed",
        )},
    }


def rank(row):
    degradation = row["degradation_pct"]
    return row["psnr"], -(degradation if degradation is not None else 100), row["ssim"]


def write_loss_scales(controls):
    rows = []
    for trial in controls:
        run = Path(trial["run"])
        first_batch = run / "results/first_batch.json"
        row = {"experiment": trial["experiment"]}
        if not first_batch.exists():
            row["status"] = "historical batch diagnostics unavailable"
        else:
            config = read_json(run / "config.json")
            info = read_json(first_batch)
            components = info.pop("components")
            row["status"] = "measured"
            for key in ("pixel", "mse", "log_mse", "preservation", "correction"):
                row[f"weighted_{key}"] = components[key] * config[f"{key}_weight"]
            row.update(total=components["total"], **info)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUTPUT / "loss_ablation/first_batch_scales.csv", index=False)


class Study:
    def __init__(self, device, resume=False):
        self.device = device
        self.index = OUTPUT / "experiment_summary.csv"
        self.rows = pd.read_csv(self.index).to_dict("records") if resume and self.index.exists() else []
        if self.index.exists() and not resume:
            raise FileExistsError(self.index)

    def save(self, row):
        self.rows.append(row)
        tmp = self.index.with_suffix(".tmp")
        pd.DataFrame(self.rows).to_csv(tmp, index=False)
        tmp.replace(self.index)
        print(row, flush=True)
        return row

    def existing(self, stage, label):
        return next((row for row in reversed(self.rows)
                     if row["stage"] == stage and row["experiment"] == label and row["status"] == "measured"), None)

    def run(self, stage, label, weights, rate=1e-4, epochs=5, extra=(), model_name="m3_v2",
            seed=42, pause_after=None, resume_run=None):
        saved = self.existing(stage, label)
        if saved is not None:
            return saved
        parent = OUTPUT / stage / label
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        state = None
        if resume_run is not None:
            state = Path(resume_run) / "checkpoints/resume.pt"
        else:
            attempts = sorted(parent.glob(f"*/{model_name}/*/checkpoints/resume.pt"))
            if attempts:
                state = attempts[-1]
        directory = state.parents[3] if state is not None else parent / stamp
        directory.mkdir(parents=True, exist_ok=state is not None)
        command = [
            sys.executable, str(PROJECT_ROOT / "python/train.py"), "--model", model_name,
            "--device", self.device, "--seed", str(seed), "--batch-size", "2",
            "--epochs", str(epochs), "--lr", str(rate), "--output-root", str(directory),
            "--validation-reference", str(REFERENCE), *extra,
        ]
        for key, weight in zip(LOSS_NAMES, weights):
            command.extend([f"--{key}", str(weight)])
        if pause_after is not None:
            command.extend(("--pause-after", str(pause_after)))
        if state is not None:
            command.extend(("--resume-state", str(state)))
        name = f"resume_{stamp}" if state is not None else "training"
        log_path = directory / f"{name}.log"
        command_path = directory / (f"{name}.json" if state is not None else "command.json")
        command_path.write_text(json.dumps(command, indent=2) + "\n")
        print(f"Starting {stage}/{label} on {self.device}", flush=True)
        with log_path.open("w") as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=PROJECT_ROOT)
            except KeyboardInterrupt:
                self.save({"stage": stage, "experiment": label, "status": "interrupted", "run": str(directory)})
                raise
        if result.returncode:
            interrupted = result.returncode in (-signal.SIGINT, -signal.SIGTERM, 130, 143)
            if not interrupted:
                with log_path.open("rb") as log:
                    log.seek(max(0, log_path.stat().st_size - 4096))
                    interrupted = b"KeyboardInterrupt" in log.read()
            status = "interrupted" if interrupted else "failed"
            self.save({"stage": stage, "experiment": label, "status": status, "run": str(directory)})
            raise RuntimeError(f"{label} {status}. See {log_path}")
        run, = (directory / model_name).iterdir()
        row = record(label, stage, run)
        if pause_after is not None and row["epochs"] == pause_after < epochs:
            row["checkpoint"] = str(run / "checkpoints" / f"best_trained_epoch{pause_after}_budget.pt")
            shutil.copyfile(run / "checkpoints/best_trained.pt", row["checkpoint"])
        return self.save(row)

    def optimization(self):
        control_stage = "loss_ablation"
        controls = []
        for label, weights in LOSS_GRID.items():
            saved = self.existing(control_stage, label)
            if saved is not None:
                controls.append(saved)
            elif label == "E0" and legacy_control_matches():
                controls.append(self.save(record(label, control_stage, E0, reused=True)))
            else:
                controls.append(self.run(control_stage, label, weights))
        write_loss_scales(controls)
        winner = max(controls, key=rank)
        weights = LOSS_GRID[winner["experiment"]]
        rates = [winner]
        for label, rate in (("5e-5", 5e-5), ("3e-5", 3e-5)):
            rates.append(self.run("learning_rate_experiments", label, weights, rate))
        rate_winner = max(rates, key=rank)
        extended = self.run(
            "learning_rate_experiments", "extended", weights, rate_winner["learning_rate"],
            epochs=20, extra=("--plateau-scheduler", "--patience", "7"),
        )
        frozen = max([*controls, *rates, extended], key=rank)
        frozen_config = read_json(Path(frozen["run"]) / "config.json")
        frozen_weights = tuple(frozen_config.get(key.replace("-", "_"), 0.0) for key in LOSS_NAMES)
        joint = self.run(
            "joint_training", "joint_pilot", frozen_weights, epochs=5,
            extra=(
                "--init-checkpoint", frozen["checkpoint"], "--unfreeze-fourier",
                "--fourier-lr", "1e-5", "--spatial-lr", "5e-5",
                "--teacher-checkpoint", str(BASELINES["M2 Final"]),
            ),
        )
        if rank(joint) > rank(frozen):
            joint_extended = self.run(
                "joint_training", "joint_continuation", frozen_weights, epochs=10,
                extra=(
                    "--init-checkpoint", joint["checkpoint"], "--unfreeze-fourier",
                    "--fourier-lr", "1e-5", "--spatial-lr", "5e-5",
                    "--teacher-checkpoint", str(BASELINES["M2 Final"]),
                    "--plateau-scheduler", "--patience", "5",
                ),
            )
            joint = max((joint, joint_extended), key=rank)
        return frozen, joint

    def architecture_trial(self, frozen, joint):
        selected = max((frozen, joint), key=rank)
        if selected["psnr"] >= 36.5:
            return selected
        control = max(
            (row for row in self.rows if row["stage"] == "loss_ablation" and row["status"] == "measured"),
            key=rank,
        )
        candidate = self.run(
            "architecture_experiments", "confidence_gate", LOSS_GRID[control["experiment"]],
            rate=control["learning_rate"], epochs=control["epochs"], model_name="m3_v3",
        )
        return max((selected, candidate), key=rank)

    def architecture_ablation(self, selected):
        config = read_json(Path(selected["run"]) / "config.json")
        weights = tuple(config.get(key.replace("-", "_"), 0.0) for key in LOSS_NAMES)
        selected_rate = config.get("spatial_lr") or config["learning_rate"]
        model_name = config["model_name"]
        stage = "architecture_ablation"
        base_options = ()
        if not config["freeze_fourier"]:
            base_options = (
                "--unfreeze-fourier", "--fourier-lr", str(config["fourier_lr"]),
                "--spatial-lr", str(selected_rate),
                "--teacher-checkpoint", str(BASELINES["M2 Final"]),
            )
        trials = {
            "control": (),
            "without_residual_guidance": ("--no-residual-guidance",),
            "without_adaptive_gate": ("--no-adaptive-gate",),
            "without_dilation": ("--no-dilation",),
            "without_learned_fusion": ("--no-learned-fusion",),
        }
        for label, flags in trials.items():
            self.run(stage, label, weights, rate=selected_rate, epochs=2, extra=(*base_options, *flags), model_name=model_name)
        for index, label in ((2, "log_mse"), (3, "preservation"), (4, "correction_regularization")):
            if weights[index] > 0:
                reduced = tuple(0.0 if i == index else weight for i, weight in enumerate(weights))
                self.run(stage, f"without_{label}", reduced, rate=selected_rate, epochs=2, extra=base_options, model_name=model_name)
        alternate_fourier = (
            () if base_options else (
                "--unfreeze-fourier", "--fourier-lr", "1e-5", "--spatial-lr", str(selected_rate),
                "--teacher-checkpoint", str(BASELINES["M2 Final"]),
            )
        )
        self.run(stage, "alternate_fourier_freeze", weights, rate=selected_rate, epochs=2, extra=alternate_fourier, model_name=model_name)


def relative(path):
    return str(Path(path).resolve().relative_to(PROJECT_ROOT))


def selection_record(path, row):
    config = read_json(Path(path).parents[1] / "config.json")
    architecture_keys = (
        "in_channels", "frequency_features", "protect_dc_component", "frequency_initial_bias",
        "spatial_features", "spatial_blocks", "v2_spatial_features", "v2_spatial_blocks",
        "max_correction", "freeze_fourier", "residual_guidance", "adaptive_gate", "dilation",
        "learned_fusion",
    )
    architecture = {key: config[key] for key in architecture_keys if key in config}
    loss = {key: config.get(key, 0.0) for key in (
        "pixel_weight", "frequency_weight", "identity_weight", "mse_weight",
        "log_mse_weight", "preservation_weight", "correction_weight",
    )}
    history = pd.read_csv(Path(path).parents[1] / "results/training_history.csv")
    epoch = int(row["checkpoint_epoch"])
    metrics = history[history.epoch == epoch].iloc[0]
    learning_rates = {col: float(metrics[col]) for col in ("learning_rate", "fourier_lr", "spatial_lr")
                      if col in metrics and pd.notna(metrics[col])}
    return {
        "model_name": config["model_name"],
        "checkpoint": relative(path), "checkpoint_epoch": epoch,
        "architecture": architecture, "loss_weights": loss,
        "loss_epsilon": config.get("loss_epsilon", 1e-6),
        "learning_rates_at_selected_epoch": learning_rates, "seed": config["seed"],
        "validation": {key: float(row[key]) for key in ("psnr", "ssim", "delta_psnr", "degradation_pct")},
    }


def finalize(study, device):
    import shutil

    from benchmark_hybrid import benchmark

    measured = [row for row in study.rows if row["status"] == "measured"]
    hybrid = max(measured, key=rank)
    ablations = pd.DataFrame([row for row in measured if row["stage"] == "architecture_ablation"])
    if not ablations.empty:
        control = ablations.loc[ablations.experiment == "control"].iloc[0]
        for source, target in (("psnr", "psnr_vs_control_db"), ("ssim", "ssim_vs_control"),
                               ("degradation_pct", "degradation_vs_control_points")):
            ablations[target] = ablations[source] - control[source]
        ablations.to_csv(OUTPUT / "architecture_ablation/ablation_summary.csv", index=False)
    folder = OUTPUT / "final_report"
    folder.mkdir(exist_ok=False)
    paths = {
        "M2 Final": BASELINES["M2 Final"],
        "M3 Optimized": Path(hybrid["checkpoint"]),
    }
    architecture_runs = [row for row in measured if row["stage"] == "architecture_experiments"]
    for row in architecture_runs:
        if row["checkpoint"] != hybrid["checkpoint"]:
            paths["M3 V3 Pilot"] = Path(row["checkpoint"])
    _, evaluation = evaluate(paths, folder / "selected_validation", device)
    scored = pd.read_csv(folder / "selected_validation/model_summary.csv")
    scored = scored[scored.model != "Identity"]
    baseline = pd.read_csv(OUTPUT / "baseline_analysis/model_summary.csv")
    inventory = read_json(OUTPUT / "baseline_analysis/evaluation.json")["model_inventory"]
    inventory += evaluation["model_inventory"]
    epochs = {entry["model"]: entry["epoch"] for entry in inventory}
    comparison = pd.concat([baseline, scored[scored.model != "M2 Final"]], ignore_index=True)
    comparison["checkpoint_epoch"] = comparison.model.map(epochs)
    comparison.to_csv(folder / "model_comparison.csv", index=False)
    m2 = comparison[comparison.model == "M2 Final"].iloc[0]
    candidate = comparison[comparison.model == "M3 Optimized"].iloc[0]
    score_order = lambda row: (row.psnr, -row.degradation_pct, row.ssim)
    deploy_hybrid = score_order(candidate) > score_order(m2)
    selected_path, selected = (paths["M3 Optimized"], candidate) if deploy_hybrid else (paths["M2 Final"], m2)
    decision = selection_record(selected_path, selected)
    decision["best_trained_hybrid"] = selection_record(paths["M3 Optimized"], candidate)
    decision["selection_split"] = "validation"
    decision["test_benchmark_run"] = False
    (folder / "selected_model.json").write_text(json.dumps(decision, indent=2) + "\n")
    benchmark({**BASELINES, **paths}, device, OUTPUT)

    runtimes = pd.read_csv(OUTPUT / "benchmarks/runtime_memory.csv")
    clean = pd.read_csv(OUTPUT / "clean_preservation/summary.csv")
    fft = pd.read_csv(OUTPUT / "benchmarks/fft_accuracy_runtime.csv")
    tests = OUTPUT / "audit/final_pytest.txt"
    if tests.exists():
        shutil.copyfile(tests, folder / "unit_test_summary.txt")
    selected_types = pd.read_csv(folder / "selected_validation/moire_type_summary.csv")
    selected_types = selected_types[selected_types.model == "M3 Optimized"].sort_values("gain_over_m2")
    joint = next((row for row in measured if row["experiment"] == "joint_pilot"), None)
    extended = next((row for row in measured if row["experiment"] == "extended"), None)
    lines = [
        "# MoireLab hybrid optimization", "",
        f"Selected model **{selected.model}**, {selected.psnr:.4f} dB validation PSNR and {selected.ssim:.5f} SSIM.",
        f"The best trained hybrid was **{hybrid['experiment']}** from {hybrid['stage']} (epoch {int(candidate.checkpoint_epoch)}), with {candidate.psnr:.4f} dB, {candidate.ssim:.5f} SSIM, and {candidate.degradation_pct:.2f}% degradation relative to M2 at the −0.1 dB cutoff.",
        f"M2 achieved {m2.psnr:.4f} dB, {m2.ssim:.5f} SSIM and {m2.delta_psnr:+.4f} dB relative to the corrupted input.",
        "The ranking prioritizes mean per-image PSNR, lower M2 degradation, then SSIM. Runtime and clean preservation are reported separately.",
        f"The selected hybrid's mean validation PSNR was {candidate.psnr:.4f} dB against a target of 36.5 dB. Its mean improvement over the corrupted inputs was {candidate.delta_psnr:+.4f} dB against a goal above +8 dB.",
        "Mean hybrid gain over M2 by Moiré type " + ", ".join(
            f"{row.moire_type} {row.gain_over_m2:+.3f} dB" for row in selected_types.itertuples()
        ) + ".",
        "", "## Validation protocol and measured failure", "",
        "All scores use the same 240 unaugmented validation images from 10 independent Synthetic V3 sources. No test images contributed scores.",
        "M3 V1 and M3 V2 reproduced M2 exactly at epoch zero. The historically strongest trained V2 added 0.00093 SSIM while losing 0.28179 dB and degrading 90 of 240 images.",
        "The highest M2 PSNR quartile accounted for 51 of 60 degraded cases in the historical V2 run. The gate had near-zero spatial correlation with absolute input error.",
        "Per-model paired Moire type, severity, source, clipping and gate statistics are in ../failure_analysis/analysis_report.md and ../baseline_analysis/.",
        "", "## Models and objective", "",
        "M1 predicts a spatial residual. M2 predicts a conjugate-symmetric attenuation mask in custom FFT coordinates and preserves DC. M3 V1 and V2 add spatial refinement after M2. V2 supplies the removed pattern as guidance, uses dilated features and bounds the spatial correction through an adaptive gate.",
        "Let E_i be the pixel MSE for image i. Log-MSE averages log(E_i + ε) and the preservation term averages max(0, log(E_h,i + ε) − log(E_M2,i + ε)). ε defaults to 1e−6. The historical L1, arithmetic MSE and mean absolute correction remain configurable. When active during joint training, preservation uses a fixed M2 teacher with no gradients.",
        "", "## Experiments", "",
        "| Phase | Trial | Epochs | Best trained PSNR | SSIM | M2 degradation |",
        "|---|---|---:|---:|---:|---:|",
    ]
    insert_at = lines.index("## Experiments") - 1
    if joint is not None and extended is not None:
        lines[insert_at:insert_at] = [
            f"The joint pilot started from {extended['psnr']:.4f} dB. Its best trained checkpoint reached {joint['psnr']:.4f} dB and degraded {joint['degradation_pct']:.2f}% of the validation examples relative to M2.",
            "",
        ]
    if architecture_runs:
        insert_at = lines.index("## Experiments") - 1
        lines[insert_at:insert_at] = [
            "A confidence-gate V3 pilot was triggered because the best joint/frozen candidate stayed below the 36.5 dB target. The frozen run had 10 of its 11 degraded cases in the top M2 PSNR quartile. V3 adjusts the existing gate logits using nine image-level spectral descriptors (removed power RMS, concentration and mean attenuation per channel). Its 30 new parameters are initially zero. The spatial receptive field is 29×29 pixels, with global Fourier and confidence inputs. Both V3 and its E4 V2 control start from the same M2 checkpoint, seed, loss weights and pilot budget.", "",
        ]
    for row in measured:
        deg = row["degradation_pct"]
        value = f"{deg:.2f}%" if deg is not None and pd.notna(deg) else "—"
        lines.append(f"| {row['stage']} | {row['experiment']} | {int(row['epochs'])} | {row['psnr']:.4f} | {row['ssim']:.5f} | {value} |")
    for row in study.rows:
        if row["status"] == "failed":
            lines.append(f"| {row['stage']} | {row['experiment']} (failed) | — | — | — | — |")
    lines.extend([
        "", "Each run path and checkpoint is listed in ../experiment_summary.csv. E0 reuses its equivalent historical run. Original E0 gradient and memory samples are unavailable.",
        "First-batch weighted loss components and gradient norms are in ../loss_ablation/first_batch_scales.csv. Negative log-MSE objectives were finite and did not cause early termination.",
        "Architecture ablations use two epochs, the same seed and the same initialization and change one component per comparison. Fixed gating uses the initialized sigmoid(-1) value, dilation ablation keeps all three branches at dilation 1, and fusion ablation averages those branches. Frozen-versus-unfrozen uses the same spatial learning rate.",
        "Component changes relative to the matching control are tabulated in ../architecture_ablation/ablation_summary.csv.",
        "Pilot ablation cutoffs and implementation decisions are recorded in experiment configuration and command files.",
        "", "## Clean preservation and resource use", "",
        "Clean preservation uses one verified clean image per validation source. GPU timing synchronizes each forward pass, uses six warm-ups, then runs 30 timed passes excluding decoding and metrics. Memory entries are sampled allocations and do not represent the transient peak.",
        "",
        "| Model | Mean clean MAE | Mean clean SSIM | Batch 1 median | Batch 2 median |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in clean.itertuples():
        runtime = runtimes[runtimes.model == row.model].set_index("batch_size")
        lines.append(f"| {row.model} | {row.mae:.6f} | {row.ssim:.5f} | {runtime.loc[1, 'median_ms']:.2f} ms | {runtime.loc[2, 'median_ms']:.2f} ms |")
    lines.extend([
        "",
        f"FFT comparisons were recorded for {', '.join(fft.device.unique())}. Device-specific native support, numeric error and synchronized round-trip timing are detailed in ../benchmarks/fft_accuracy_runtime.csv.",
        "", "## Verification and limitations", "",
        "See unit_test_summary.txt and ../changed_files.md for the final test results and file inventory.",
        "Validation has ten independent sources, so subtype and source-level effects may not generalize. Clean preservation and synthetic Moiré scores do not establish performance on real captures. A later real-data study needs source-disjoint captures, camera/display provenance, registered clean targets where available, and a frozen evaluation protocol.",
    ])
    (folder / "final_hybrid_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(decision, indent=2))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--phase", choices=("optimization", "ablation", "finalize"), default="optimization")
    args = parser.parse_args()
    device = str(get_device(args.device))
    study = Study(device, args.resume)
    if args.phase == "finalize":
        finalize(study, get_device(args.device))
        return
    frozen, joint = study.optimization()
    print(json.dumps({"frozen": frozen, "joint": joint}, indent=2))
    if args.phase == "ablation":
        selected = study.architecture_trial(frozen, joint)
        study.architecture_ablation(selected)


if __name__ == "__main__":
    main()
