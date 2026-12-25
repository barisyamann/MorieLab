"""Paired evaluation on the Synthetic V3 validation split."""
import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import PROJECT_ROOT, TrainingConfig
from dataset import MoireDataset, validate_source_splits
from device import get_device, synchronize_device
from metrics import batch_mse, batch_psnr, batch_ssim
from train import build_model

OUTPUT = PROJECT_ROOT / "outputs/hybrid_optimization"
RUNS = PROJECT_ROOT / "outputs/deep_learning"
BASELINES = {
    "M1 Final": RUNS / "m1/20261213_153621_374987/checkpoints/best.pt",
    "M2 Final": RUNS / "m2/20261213_160926_280732/checkpoints/best.pt",
    "M3 V1 Last": RUNS / "m3/20261213_163953_109753/checkpoints/last.pt",
    "M3 V2 Best Trained": RUNS / "m3_v2/20261213_165819_933786/checkpoints/best_trained.pt",
    "M3 V2 Last": RUNS / "m3_v2/20261213_165819_933786/checkpoints/last.pt",
}
INITIAL = {
    "M3 V1 Epoch 0": BASELINES["M3 V1 Last"].with_name("initial.pt"),
    "M3 V2 Epoch 0": BASELINES["M3 V2 Last"].with_name("initial.pt"),
}
CATEGORIES = (
    "strong_degradation", "degradation", "approximately_unchanged",
    "improvement", "strong_improvement",
)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    keys = {field.name for field in fields(TrainingConfig)}
    settings = {name: value for name, value in checkpoint["config"].items() if name in keys}
    settings.update(model_name=checkpoint["model_name"], init_checkpoint=path)
    model = build_model(TrainingConfig(**settings)).to(device).eval()
    return model, checkpoint["epoch"]


def summarize(frame, groups):
    return frame.groupby(groups, sort=False, dropna=False).agg(
        pairs=("id", "size"), psnr=("output_psnr", "mean"),
        delta_psnr=("delta_psnr", "mean"), ssim=("output_ssim", "mean"),
        mse=("output_mse", "mean"), mean_log10_mse=("log10_mse", "mean"),
        raw_mse=("raw_output_mse", "mean"), mae=("mae", "mean"),
        gain_over_m2=("hybrid_gain_over_m2", "mean"),
        ssim_gain_over_m2=("hybrid_ssim_gain_over_m2", "mean"),
        degradation_pct=("m2_degraded", lambda values: 100 * values.mean()),
        inference_ms=("inference_ms", "mean"),
    ).reset_index()


def spatial_correlation(first, second):
    first = first.flatten(1)
    second = second.flatten(1)
    first = first - first.mean(1, keepdim=True)
    second = second - second.mean(1, keepdim=True)
    denominator = first.norm(dim=1) * second.norm(dim=1)
    ratio = (first * second).sum(1) / denominator.clamp_min(1e-12)
    return torch.where(denominator > 0, ratio, float("nan"))


@torch.inference_mode()
def evaluate(paths, output, device, batch_size=2, check_initial=False, reference=None, *,
             split="validation", dataset_root=None):
    output.mkdir(parents=True, exist_ok=False)
    dataset = MoireDataset(split=split, augment=False, **({"root": dataset_root} if dataset_root else {}))
    models = {"Identity": (torch.nn.Identity().to(device), None)} if reference is None else {}
    models.update({label: load_model(path, device) for label, path in paths.items()})
    initial = {label: load_model(path, device)[0] for label, path in INITIAL.items()} if check_initial else {}
    max_diffs = dict.fromkeys(initial, 0.0)
    exact_counts = dict.fromkeys(initial, 0)
    inventory = []
    for label, (model, epoch) in models.items():
        inventory.append({
            "model": label, "checkpoint": str(paths.get(label, "")), "epoch": epoch,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        })
        for _ in range(3):
            model(torch.zeros(batch_size, 3, 256, 256, device=device))
    rows = []
    for batch in DataLoader(dataset, batch_size=batch_size):
        x, y = batch["corrupted"].to(device), batch["clean"].to(device)
        inputs = dict(input_psnr=batch_psnr(x, y), input_ssim=batch_ssim(x, y), input_mse=batch_mse(x, y))
        for label, (model, _) in models.items():
            synchronize_device(device)
            start = time.perf_counter()
            raw = model(x)
            synchronize_device(device)
            elapsed = 1000 * (time.perf_counter() - start) / len(x)
            if label == "M2 Final":
                for initial_label, initial_model in initial.items():
                    sample_diff = (initial_model(x) - raw).abs().flatten(1).amax(1)
                    max_diffs[initial_label] = max(max_diffs[initial_label], sample_diff.max().item())
                    exact_counts[initial_label] += (sample_diff == 0).sum().item()
            clipped = raw.clamp(0, 1)
            columns = {
                **inputs,
                "output_psnr": batch_psnr(clipped, y),
                "output_ssim": batch_ssim(clipped, y),
                "output_mse": batch_mse(clipped, y),
                "raw_output_mse": (raw - y).square().flatten(1).mean(1),
                "mae": (clipped - y).abs().flatten(1).mean(1),
            }
            if hasattr(model, "fourier_branch"):
                _, details = model(x, return_details=True)
                correction = details["spatial_residual"].abs().flatten(1)
                columns.update(mean_correction=correction.mean(1), max_correction=correction.amax(1))
                if "gate" in details:
                    gate = details["gate"].flatten(1)
                    error = (x - y).abs().mean(1)
                    spatial_gate = details["gate"].mean(1)
                    fourier_clipped = details["fourier_restored"].clamp(0, 1)
                    m2_residual = fourier_clipped - y
                    fourier_error = m2_residual.abs().mean(1)
                    if reference is not None:
                        applied = fourier_clipped - clipped
                        columns.update(
                            correction_energy=applied.square().flatten(1).mean(1),
                            correction_alignment=(2 * m2_residual * applied).flatten(1).mean(1),
                            worsened_pixel_fraction=((clipped - y).abs() > m2_residual.abs()).float().flatten(1).mean(1),
                        )
                    columns.update(
                        gate_mean=gate.mean(1), gate_std=gate.std(1, unbiased=False),
                        gate_saturation=((gate <= 0.05) | (gate >= 0.95)).float().mean(1),
                        gate_input_error_correlation=spatial_correlation(spatial_gate, error),
                        gate_fourier_error_correlation=spatial_correlation(spatial_gate, fourier_error),
                    )
            columns = {key: np.asarray(value.cpu() if torch.is_tensor(value) else value) for key, value in columns.items()}
            for index, image_id in enumerate(batch["id"]):
                rows.append({
                    "id": image_id, "source_id": batch["source_id"][index],
                    "moire_type": batch["model"][index], "severity": batch["severity"][index],
                    "model": label, "inference_ms": elapsed,
                    **{key: value[index] for key, value in columns.items()},
                })
    frame = pd.DataFrame(rows)
    frame["delta_psnr"] = frame.output_psnr - frame.input_psnr
    frame["delta_ssim"] = frame.output_ssim - frame.input_ssim
    frame["clipped_output_mse"] = frame.output_mse
    frame["log10_mse"] = np.log10(frame.output_mse.clip(lower=1e-12))
    m2 = (frame[frame.model == "M2 Final"] if reference is None else reference).set_index("id")
    if not m2.empty:
        assert m2.index.is_unique and len(m2) == len(dataset)
        frame["m2_psnr"] = frame.id.map(m2.output_psnr)
        frame["hybrid_psnr"] = frame.output_psnr.where(frame.model.str.startswith("M3"))
        frame["hybrid_gain_over_m2"] = frame.output_psnr - frame.m2_psnr
        frame["hybrid_ssim_gain_over_m2"] = frame.output_ssim - frame.id.map(m2.output_ssim)
        gain = frame.hybrid_gain_over_m2
        frame["m2_degraded"] = gain < -0.1
        frame["paired_category"] = np.select(
            [gain < -1, gain < -0.1, gain <= 0.1, gain <= 1],
            CATEGORIES[:-1], default=CATEGORIES[-1],
        )
    frame.to_csv(output / "per_image_metrics.csv", index=False)
    summary = summarize(frame, ["model"])
    for key in ("moire_type", "severity", "source_id"):
        filename = "source" if key == "source_id" else key
        summarize(frame, ["model", key]).to_csv(output / f"{filename}_summary.csv", index=False)
    summary.to_csv(output / "model_summary.csv", index=False)
    frame[frame.model.str.startswith("M3") & frame.m2_degraded].sort_values(
        "hybrid_gain_over_m2"
    ).to_csv(output / "failure_cases.csv", index=False)
    if "gate_mean" in frame:
        gate_columns = [col for col in frame.columns if col.startswith("gate_")]
        frame.loc[frame.gate_mean.notna(), ["id", "model", *gate_columns]].to_csv(
            output / "gate_statistics.csv", index=False
        )
    metadata = {
        "split": split, f"{split}_pairs": len(dataset), "device": str(device),
        "cpu_fallback": device.type == "cpu", "torch_version": str(torch.__version__),
        "split_integrity": validate_source_splits(
            dataset.root, require_train_validation=split != "test"
        ), "model_inventory": inventory,
        "epoch_zero_max_raw_difference": max_diffs, "epoch_zero_exact_pairs": exact_counts,
        "moire_types": sorted(frame.moire_type.unique()), "severity_levels": sorted(frame.severity.unique()),
    }
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(summary.to_string(index=False), flush=True)
    return frame, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", default=2, type=int)
    parser.add_argument("--output", default=OUTPUT / "baseline_analysis", type=Path)
    parser.add_argument("--candidate", action="append", default=[], type=Path)
    args = parser.parse_args()
    paths = BASELINES if not args.candidate else {
        "M2 Final": BASELINES["M2 Final"],
        **{f"M3 Candidate {i}": path for i, path in enumerate(args.candidate, 1)},
    }
    evaluate(paths, args.output, get_device(args.device), args.batch_size, not args.candidate)


if __name__ == "__main__":
    main()
