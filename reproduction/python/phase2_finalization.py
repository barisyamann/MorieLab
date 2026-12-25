"""Validate phase-2 artifacts and write the frozen Synthetic V3 profiles."""
import json
import shutil
from pathlib import Path

import pandas as pd
import torch

from dataset import validate_source_splits
from phase2 import INDEX, PHASE, digest, model_paths, verify_references
from phase2_benchmarks import clean_preservation, interleaved_batch_one, runtime_benchmark
from phase2_validation import OPT, cached_baseline, group_metrics, load_csv, source_bootstrap, write_report
from evaluate import evaluate


def plain(value):
    return json.loads(pd.Series(value, dtype=object).to_json())


def freeze_profile(path, name, score, clean, runtime, gamma):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    architecture = {key: config[key] for key in (
        "in_channels", "frequency_features", "frequency_initial_bias", "protect_dc_component",
        "v2_spatial_features", "v2_spatial_blocks", "freeze_fourier", "max_correction",
        "residual_guidance", "adaptive_gate", "dilation", "learned_fusion",
    ) if key in config}
    architecture["global_correction_gamma"] = gamma
    history = pd.read_csv(path.parents[1] / "results/training_history.csv")
    selected_epoch = history.loc[history.epoch.eq(checkpoint["epoch"])].iloc[0]
    learning_rate = selected_epoch.get("learning_rate", config["learning_rate"])
    if pd.isna(learning_rate):
        learning_rate = config["learning_rate"]
    weights = ("pixel_weight", "frequency_weight", "identity_weight", "mse_weight", "log_mse_weight",
               "preservation_weight", "correction_weight")
    losses = {key: config.get(key, 0.0) for key in weights}
    if checkpoint["model_name"] == "m2":
        losses = {key: losses[key] for key in ("pixel_weight", "frequency_weight", "identity_weight")}
    return {
        "model_name": checkpoint["model_name"], "label": name,
        "checkpoint_path": str(path.relative_to(PHASE.parents[2])),
        "checkpoint_sha256": digest(path), "architecture": architecture, "seed": config["seed"],
        "learning_rate": float(learning_rate),
        "loss_weights": losses, "best_epoch": checkpoint["epoch"],
        "validation_split": "validation", "dataset": "synthetic_v3",
        "validation_psnr": float(score["mean_psnr"]), "validation_ssim": float(score["ssim"]),
        "degradation_rate": float(score["degradation_rate"]),
        "parameter_count": int(runtime.iloc[0].parameters),
        "runtime": [
            {"batch_size": int(row.batch_size), "device": row.device, "median_ms": row.median_ms,
             "mean_ms": row.mean_ms, "p95_ms": row.p95_ms, "throughput_images_per_s": row.throughput_images_per_s}
            for row in runtime.itertuples()
        ],
        "clean_image_metrics": plain(clean.to_dict()),
        "test_evaluation_performed": False,
    }


def recheck():
    verified = json.loads((PHASE / "verification.json").read_text())
    for entry in verified["checkpoints"]:
        if digest(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Earlier checkpoint changed: {entry['path']}")
    return {
        "reference_files_matched": verify_references(),
        "earlier_checkpoint_hashes_matched": len(verified["checkpoints"]),
        "dataset_splits": validate_source_splits(),
    }



def quality_seed(seeds):
    """Screen 20-epoch results for score, stability, and clean preservation."""
    complete = seeds[seeds.epoch_budget == 20]
    original = complete[complete.seed == 42].iloc[0]
    candidates = complete[
        (complete.psnr >= original.psnr - 0.02)
        & (complete.ssim >= original.ssim - 0.001)
        & (complete.degradation_pct <= original.degradation_pct - 1)
        & (complete.clean_mae <= original.clean_mae + 0.0002)
    ]
    if candidates.empty:
        return original
    return candidates.sort_values(["degradation_pct", "psnr", "ssim"], ascending=[True, False, False]).iloc[0]

def finalize(device):
    output = PHASE / "final"
    output.mkdir(parents=True, exist_ok=True)
    for required in (
        "validation/statistical_analysis.md", "validation/remaining_failure_report.md",
        "ablation/architecture_ablation_report.md", "fft/fft_benchmark_report.md",
        "runtime/runtime_report.md", "clean/clean_preservation_report.md", "seeds/reproducibility_report.md",
        "optimization/optimization_decision.md", "final_pytest.txt",
    ):
        if not (PHASE / required).is_file():
            raise FileNotFoundError(f"Missing completed Phase 2 artifact: {required}")
    verification = recheck()
    (output / "repository_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    paths = model_paths()
    frame = load_csv(PHASE / "validation/final_per_image_metrics.csv")
    comparison = group_metrics(frame, ["model"]).set_index("model")
    runtime = pd.read_csv(PHASE / "runtime/runtime_benchmark.csv")
    source = pd.read_csv(PHASE / "validation/source_level_comparison.csv")
    intervals = pd.read_csv(PHASE / "validation/bootstrap_confidence_intervals.csv").set_index("metric")
    seeds = pd.read_csv(PHASE / "seeds/seed_experiments.csv")
    seed_stats = pd.read_csv(PHASE / "seeds/seed_aggregate_statistics.csv").set_index("epoch_budget")
    clean = pd.read_csv(PHASE / "clean/clean_preservation_summary.csv").set_index("model")
    scale = pd.read_csv(PHASE / "optimization/correction_scaling_summary.csv").sort_values(
        ["psnr", "degradation_rate", "ssim"], ascending=[False, True, False]
    ).iloc[0]
    gamma = float(scale.gamma)
    chosen_seed = quality_seed(seeds)
    hybrid_path = paths[OPT]
    score = comparison.loc[OPT].copy()
    clean_score = clean.loc[OPT]
    hybrid_runtime = runtime[runtime.model == OPT]
    selected_ci = intervals.loc["psnr_gain_db"].to_dict()
    if chosen_seed.seed != 42:
        hybrid_path = Path(chosen_seed.checkpoint)
        gamma = 1.0
        selected_validation = output / "selected_candidate_validation"
        if not (selected_validation / "evaluation.json").exists():
            evaluate({OPT: hybrid_path}, selected_validation, device,
                     reference=cached_baseline().query("model == 'M2 Final'"))
        scored = load_csv(selected_validation / "per_image_metrics.csv")
        score = group_metrics(scored, ["model"]).set_index("model").loc[OPT]
        comparison.loc[f"M3 V2 Selected (seed {int(chosen_seed.seed)})"] = score
        clean_label = f"Seed {int(chosen_seed.seed)}, budget 20"
        clean_score = pd.read_csv(PHASE / "seeds/clean/clean_preservation_summary.csv").set_index("model").loc[clean_label]
        selected_source = scored.groupby("source_id", as_index=False).agg(
            psnr_gain_db=("hybrid_gain_over_m2", "mean"),
            ssim_gain=("hybrid_ssim_gain_over_m2", "mean"),
            degradation_rate=("m2_degraded", "mean"),
        )
        selected_source.to_csv(selected_validation / "source_level_comparison.csv", index=False)
        selected_ci = source_bootstrap(selected_source.psnr_gain_db.to_numpy())
        pd.DataFrame([{"metric": "psnr_gain_db", **selected_ci},
                      {"metric": "ssim_gain", **source_bootstrap(selected_source.ssim_gain.to_numpy())}]).to_csv(
            selected_validation / "bootstrap_confidence_intervals.csv", index=False
        )
        selected_benchmark = output / "selected_candidate_runtime"
        measured = selected_benchmark / "runtime_benchmark.csv"
        hybrid_runtime = (pd.read_csv(measured) if measured.exists() else
                          runtime_benchmark({OPT: hybrid_path}, device, selected_benchmark, scored))
    elif gamma != 1.0:
        _, scaled = clean_preservation({OPT: hybrid_path}, device, output / "scaled_clean", gamma=gamma, panels=False)
        clean_score = scaled.loc[OPT]
        score["mean_psnr"], score["ssim"], score["degradation_rate"] = scale.psnr, scale.ssim, scale.degradation_rate
    baseline = freeze_profile(paths["M2"], "M2", comparison.loc["M2"], clean.loc["M2"],
                              runtime[runtime.model == "M2"], None)
    hybrid = freeze_profile(hybrid_path, OPT, score, clean_score, hybrid_runtime, gamma)
    if gamma != 1.0:
        hybrid["runtime_scope"] = "Unscaled frozen checkpoint except for the interleaved batch-1 check."
    retest_file = PHASE / "runtime/interleaved_batch1_check.csv"
    retest = (pd.read_csv(retest_file).set_index("model") if retest_file.exists()
              else interleaved_batch_one({**paths, OPT: hybrid_path}, device, PHASE / "runtime", gamma))
    baseline["runtime_interleaved_batch1"] = plain(retest.loc["M2"].to_dict())
    hybrid["runtime_interleaved_batch1"] = plain(retest.loc[OPT].to_dict())
    hybrid["source_psnr_bootstrap"] = plain(selected_ci)
    complete = seeds[seeds.epoch_budget == 20]
    gain_low, gain_high = intervals.loc["psnr_gain_db", ["ci_2_5", "ci_97_5"]]
    gain = hybrid["validation_psnr"] - baseline["validation_psnr"]
    ratio = retest.loc[OPT, "median_ms"] / retest.loc["M2", "median_ms"]
    primary = baseline
    selection = {
        **primary, "default_profile": "lightweight", "quality_alternative": "selected_hybrid_model.json",
        "selection_basis": "Small validation gain relative to inference cost and only 10 reused validation sources.",
    }
    for name, values in (("selected_model", selection), ("selected_lightweight_model", baseline),
                         ("selected_hybrid_model", hybrid)):
        (output / f"{name}.json").write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    comparison.reset_index().to_csv(output / "final_model_comparison.csv", index=False)
    shutil.copyfile(INDEX, output / "final_experiment_summary.csv")
    shutil.copyfile(PHASE / "final_pytest.txt", output / "unit_test_summary.txt")
    write_report(output / "final_model_selection_report.md", "Synthetic V3 model selection", [
        f"**Default, lightweight profile: M2.** {baseline['validation_psnr']:.4f} dB PSNR, {baseline['validation_ssim']:.5f} SSIM and {baseline['parameter_count']:,} parameters. Batch-1 median {baseline['runtime'][0]['median_ms']:.3f} ms.",
        f"**Quality-oriented profile: frozen M3 V2, seed {hybrid['seed']}, epoch {hybrid['best_epoch']}, gamma {gamma:g}.** {hybrid['validation_psnr']:.4f} dB and {hybrid['validation_ssim']:.5f} SSIM. {hybrid['parameter_count']:,} parameters and a batch-1 checkpoint median of {hybrid['runtime'][0]['median_ms']:.3f} ms. Degradation relative to M2: {100*hybrid['degradation_rate']:.2f}%.",
        f"Mean PSNR gain of the quality profile {gain:+.4f} dB, interleaved batch-1 inference cost {ratio:.2f}×. 10-source 95% CI of the selected checkpoint at gamma 1: [{selected_ci['ci_2_5']:+.4f}, {selected_ci['ci_97_5']:+.4f}] dB. {len(complete)} seeds in the 20-epoch budget, mean PSNR {complete.psnr.mean():.4f} dB.",
        f"Clean-source MAE is {baseline['clean_image_metrics']['mae']:.7f} for M2 and {hybrid['clean_image_metrics']['mae']:.7f} for the selected hybrid. The default profile accounts for the limited validation scope and the latency cost. The selection rule looked for at least a 1 percentage point drop in degradation, giving up at most 0.02 dB PSNR, 0.001 SSIM and +0.0002 clean MAE relative to seed 42. Candidates that passed were compared by degradation, PSNR and SSIM, in that order.",
        f"Because V2's batch-1 times were more variable in the first measurement, M2, the selected V2 and V3 were measured interleaved on the same image. Medians: M2 {retest.loc['M2', 'median_ms']:.3f} ms, V2 {retest.loc[OPT, 'median_ms']:.3f} ms, V3 {retest.loc['M3 V3 Pilot', 'median_ms']:.3f} ms. [Interleaved check](../runtime/interleaved_batch1_check.csv).",
        "Checkpoint SHA-256 values, training seeds, loss and generation settings were frozen in JSON files.",
    ])
    fft = pd.read_csv(PHASE / "fft/fft_accuracy.csv")
    gradients = pd.read_csv(PHASE / "fft/fft_gradient_accuracy.csv")
    ablation = pd.read_csv(PHASE / "ablation/architecture_ablation_summary.csv")
    failures = pd.read_csv(PHASE / "validation/remaining_failure_cases.csv")
    native = fft.query("implementation == 'pytorch' and device == 'mps'")
    custom = fft.query("implementation == 'custom' and status == 'measured'")
    gradient_error = gradients.query("implementation == 'custom' and status == 'measured'").relative_l2_error.max()
    gates = pd.read_csv(PHASE / "validation/gate_residual_analysis.csv")
    gate = gates[gates.model == OPT]
    write_report(output / "final_hybrid_report.md", "MoireLab Phase 2 final validation report", [
        f"**M2 is the default model, frozen M3 V2 the quality profile.** The selection was frozen with Synthetic V3 validation. The quality profile gave a {gain:+.4f} dB gain and {ratio:.2f}× batch-1 checkpoint latency. [Model selection](final_model_selection_report.md).",
        "The first M3 V2 often degraded good Fourier restorations: 51 of M2's best 60 samples regressed. With log-MSE and M2 preservation, the long frozen model reached 36.1469 dB and 4.58% degradation. The joint pilot lowered PSNR to 36.1100 dB. V3 did not beat V2's score under the same epoch budget. [First failure analysis](../../failure_analysis/analysis_report.md).",
        f"A0–A7 were compared with the same two-epoch budget. Largest absolute difference to A0: {ablation.psnr_vs_a0_db.abs().max():.4f} dB. The joint pilot was not counted as a matched comparison because of its separate initialisation and LR. [Ablation](../ablation/architecture_ablation_report.md).",
        f"Seed groups with the same budget were reported separately. 5-epoch mean {seed_stats.loc[5, 'psnr_mean']:.4f} dB. 20-epoch mean {seed_stats.loc[20, 'psnr_mean']:.4f} dB, standard deviation {seed_stats.loc[20, 'psnr_std']:.4f} dB. [Seed analysis](../seeds/reproducibility_report.md).",
        f"In the source pairing of the first optimised seed 42, the mean gain was positive on {(source.psnr_gain_db > 0).sum()}/10 sources. 95% PSNR interval [{gain_low:+.4f}, {gain_high:+.4f}] dB. Because validation was reused and there are only 10 independent sources, the inference is exploratory. [Statistics](../validation/statistical_analysis.md).",
        f"In the first optimised seed 42 gamma 1 model, {len(failures)} images are more than 0.1 dB behind M2. Mean correlation of the gate with the remaining M2 error: {gate.gate_fourier_error_correlation.mean():+.4f}. Eight moiré types, three severity groups and separate error panels are available. [Type and severity summary](../validation/remaining_failure_report.md).",
        "[Clean-image preservation](../clean/clean_preservation_report.md) compared 10 unique sources. [Runtime and memory](../runtime/runtime_report.md) covers batch 1/2/4, 20 warm-up runs and 100 measurements. Snapshot memory values should not be read as true peaks.",
        f"Custom FFT/IFFT was measured at sizes 32–1024. Largest relative forward error {custom.relative_l2_error.max():.3g}, largest relative gradient error {gradient_error:.3g}. MPS native FFT/IFFT measured cells: {int(native.status.eq('measured').sum())}/{len(native)}. [FFT report](../fft/fft_benchmark_report.md).",
        f"In the final verification, {verification['reference_files_matched']} reference SHA-256 values and {verification['earlier_checkpoint_hashes_matched']} earlier checkpoint hashes matched. [Test summary](unit_test_summary.txt), [file changes](changed_files.md), [remaining work](remaining_tasks.md).",
    ])
    write_report(output / "remaining_tasks.md", "Remaining work and scope", [
        "The final restoration measurement on the Synthetic V3 test split was outside the scope of this stage. The validation profiles were frozen before that measurement.",
        "Real moiré data integration and generalisation checks on independent scenes come in the next stage. The 10 validation sources used for model selection do not provide independent external validation.",
        "The earlier partial A1 record was kept as interrupted. The new full two-epoch A1 is in a separate record. Joint and V3 were not extended. The reasons for the conditional experiments are in the related ablation, seed and optimisation reports.",
    ])
    write_report(output / "changed_files.md", "Phase 2 file changes", [
        "- `python/evaluate.py` cached M2 pairing and gate error correlations\n- `python/train.py` and `python/training_resume.py` epoch snapshot, pause and full optimizer/scheduler/RNG resume\n- `python/optimize_hybrid.py` interruption states and a restartable run record\n- `python/transforms/custom_fft.py` builds the bit-reversal cache as a normal tensor, which keeps backward working after inference. The FFT maths and normalisation are unchanged.",
        "- `python/phase2.py` validation, ablation and stage runner\n- `python/phase2_validation.py` source bootstrap, type/severity, remaining failures and panels\n- `python/phase2_benchmarks.py` clean source, inference and FFT benchmark\n- `python/phase2_optimization.py` seed and gamma comparison\n- `python/phase2_finalization.py` profiles and final reports",
        "- `python/tests/test_phase2.py` paired statistics, scaling and bit-exact CPU pause/resume check\n- `outputs/hybrid_optimization/phase2/` new measurements and reports. The state of the earlier interrupted row was corrected in the experiment table.",
    ])
    shutil.copyfile(PHASE / "reproduce_experiments.sh", output / "reproduce_experiments.sh")
    (output / "reproduce_experiments.sh").chmod(0o755)
    print(f"Final profiles and report saved to {output}", flush=True)
