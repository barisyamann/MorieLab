"""Benchmark existing and selected hybrid checkpoints on Synthetic V3 validation."""
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import MoireDataset
from device import get_device, synchronize_device
from evaluate import BASELINES, OUTPUT, load_model
from metrics import batch_mse, batch_psnr, batch_ssim
from train import device_memory
from transforms.custom_fft import fft2d, ifft2d


def timed(operation, device, repeats=30, memory=False):
    for _ in range(6):
        operation()
    times, samples = [], []
    for _ in range(repeats):
        synchronize_device(device)
        start = time.perf_counter()
        result = operation()
        synchronize_device(device)
        times.append(time.perf_counter() - start)
        if memory:
            samples.append(device_memory(device))
        del result
    return np.asarray(times), [sample for sample in samples if sample is not None]


def training_stats(checkpoint):
    history_path = checkpoint.parents[1] / "results/training_history.csv"
    if not history_path.exists():
        return {}
    history = pd.read_csv(history_path)
    return {
        "historical_training_seconds_per_epoch": history.train_seconds.median(),
        "historical_epoch_with_validation_seconds": history.epoch_seconds.median(),
    }


@torch.inference_mode()
def benchmark(paths, device, output):
    dataset = MoireDataset(split="validation")
    source_images = {}
    for row in dataset.metadata.itertuples():
        clean = dataset._load_image(dataset.clean_files[row.ID])
        reference = source_images.setdefault(row.SourceID, clean)
        if not torch.equal(clean, reference):
            raise ValueError(f"Multiple clean images for source {row.SourceID}")
    rows, preservation = [], []
    for label, checkpoint in paths.items():
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        model, epoch = load_model(checkpoint, device)
        for batch_size in (1, 2):
            x = torch.stack(list(source_images.values())[:batch_size]).to(device)
            memory_before = device_memory(device)
            durations, allocations = timed(lambda: model(x), device, memory=True)
            rows.append({
                "model": label, "checkpoint": str(checkpoint), "checkpoint_epoch": epoch,
                "device": str(device), "batch_size": batch_size,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "checkpoint_bytes": checkpoint.stat().st_size, "measurements": len(durations),
                "mean_ms": durations.mean() * 1000, "median_ms": np.median(durations) * 1000,
                "p95_ms": np.percentile(durations, 95) * 1000,
                "images_per_second": batch_size / durations.mean(),
                "allocated_before_bytes": memory_before,
                "sampled_max_allocated_bytes": max(allocations, default=None),
                **training_stats(checkpoint),
            })
        for source_id, clean in source_images.items():
            x = clean.unsqueeze(0).to(device)
            correction = None
            if hasattr(model, "fourier_branch"):
                raw, details = model(x, return_details=True)
                correction = details["spatial_residual"].abs().mean().item()
            else:
                raw = model(x)
            restored = raw.clamp(0, 1)
            error = restored - x
            preservation.append({
                "model": label, "source_id": source_id,
                "mse": batch_mse(restored, x).item(), "mae": error.abs().mean().item(),
                "psnr": batch_psnr(restored, x).item(), "ssim": batch_ssim(restored, x).item(),
                "max_pixel_error": error.abs().amax().item(), "mean_correction": correction,
                "color_deviation_mean_channel_bias": error.mean(dim=(-2, -1)).abs().mean().item(),
                "exact_identity": bool(torch.equal(restored, x)),
                "within_one_code_value_pct": 100 * (error.abs() <= 1 / 255 + 1e-7).float().mean().item(),
            })
        del model
    performance = output / "benchmarks"
    performance.mkdir(exist_ok=False)
    pd.DataFrame(rows).to_csv(performance / "runtime_memory.csv", index=False)
    clean_folder = output / "clean_preservation"
    clean_folder.mkdir(exist_ok=False)
    frame = pd.DataFrame(preservation)
    frame.to_csv(clean_folder / "per_source.csv", index=False)
    frame.drop(columns="source_id").groupby("model", sort=False).mean(numeric_only=True).to_csv(clean_folder / "summary.csv")
    fft_benchmark(device, performance)


@torch.inference_mode()
def fft_benchmark(preferred_device, output):
    rows = []
    for device in dict.fromkeys((preferred_device, torch.device("cpu"))):
        generator = torch.Generator().manual_seed(42)
        source = torch.rand(2, 3, 256, 256, generator=generator)
        x = source.to(device)
        reference = torch.fft.fft2(source, norm="ortho")
        real, imag = fft2d(x, norm="ortho")
        restored, residual_imag = ifft2d(real, imag, norm="ortho")
        accuracy = {
            "max_real_error_vs_cpu_reference": (real.cpu() - reference.real).abs().max().item(),
            "max_imag_error_vs_cpu_reference": (imag.cpu() - reference.imag).abs().max().item(),
            "max_round_trip_real_error": (restored - x).abs().max().item(),
            "max_round_trip_imag_error": residual_imag.abs().max().item(),
        }
        def custom():
            return ifft2d(*fft2d(x, norm="ortho"), norm="ortho")

        def native():
            return torch.fft.ifft2(torch.fft.fft2(x, norm="ortho"), norm="ortho")

        for name, operation in (("custom", custom), ("torch", native)):
            row = {"method": name, "device": str(device), "batch_size": 2, "status": "measured"}
            try:
                samples, _ = timed(operation, device)
                row.update(median_ms=np.median(samples) * 1000, p95_ms=np.percentile(samples, 95) * 1000)
                if name == "custom":
                    row.update(accuracy)
            except (NotImplementedError, RuntimeError) as error:
                if name == "custom" or device.type != "mps":
                    raise
                row.update(status="unsupported", detail=str(error))
            rows.append(row)
    pd.DataFrame(rows).to_csv(output / "fft_accuracy_runtime.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    paths = dict(BASELINES)
    if args.candidate:
        paths["Optimized Hybrid"] = args.candidate
    benchmark(paths, get_device(args.device), args.output)


if __name__ == "__main__":
    main()
