"""Clean-image, model runtime, and custom FFT benchmarks for phase 2."""
import gc
import io
import resource
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from benchmark_hybrid import training_stats
from dataset import MoireDataset
from device import synchronize_device
from evaluate import OUTPUT, load_model
from metrics import batch_mse, batch_psnr, batch_ssim
from phase2_validation import OPT, save_plot, write_report
from transforms.custom_fft import fft2d, ifft2d


def unique_clean_samples(dataset):
    samples = {}
    for row in dataset.metadata.itertuples():
        image = dataset._load_image(dataset.clean_files[row.ID])
        if row.SourceID in samples:
            if not torch.equal(samples[row.SourceID][1], image):
                raise ValueError(f"Clean source {row.SourceID} has different decoded pixels.")
        else:
            samples[row.SourceID] = (row.ID, image)
    if len(samples) != 10:
        raise ValueError("Ten independent clean validation sources are required.")
    return samples


def display_rgb(tensor):
    return tensor.detach().cpu().clamp(0, 1).squeeze(0).permute(1, 2, 0).numpy()


@torch.inference_mode()
def clean_preservation(paths, device, output, gamma=1.0, panels=True):
    output.mkdir(parents=True, exist_ok=True)
    dataset = MoireDataset(split="validation")
    samples = unique_clean_samples(dataset)
    rows = []
    for label, path in paths.items():
        model, _ = load_model(path, device)
        has_fourier = hasattr(model, "frequency_cnn") or hasattr(model, "fourier_branch")
        figure, axes = plt.subplots(10, 4, figsize=(8, 19)) if panels else (None, None)
        for i, (source, (image_id, image)) in enumerate(samples.items()):
            x = image[None].to(device)
            details = {}
            if has_fourier:
                result, details = model(x, return_details=True)
            else:
                result = model(x)
            correction = details.get("spatial_residual")
            if gamma != 1.0:
                if correction is None:
                    raise ValueError("Scaling requires a spatial residual.")
                correction = gamma * correction
                result = details["fourier_restored"] - correction
            clipped = result.clamp(0, 1)
            error = clipped - x
            bias = error.mean(dim=(-2, -1))[0].tolist()
            rows.append({
                "model": label, "id": image_id, "source_id": source,
                "mse": batch_mse(clipped, x).item(), "mae": error.abs().mean().item(),
                "psnr": batch_psnr(clipped, x).item(), "ssim": batch_ssim(clipped, x).item(),
                "max_pixel_error": error.abs().max().item(),
                "mean_correction": correction.abs().mean().item() if correction is not None else np.nan,
                "max_correction": correction.abs().max().item() if correction is not None else np.nan,
                "r_mean_deviation": bias[0], "g_mean_deviation": bias[1], "b_mean_deviation": bias[2],
                "mean_absolute_channel_bias": np.abs(bias).mean(),
                "clipping_ratio": ((result < 0) | (result > 1)).float().mean().item(),
                "exact_identity": bool(torch.equal(clipped, x)),
            })
            if panels:
                axes[i, 0].imshow(display_rgb(x))
                axes[i, 1].imshow(display_rgb(clipped))
                axes[i, 2].imshow(error[0].abs().mean(0).cpu(), cmap="magma", vmin=0, vmax=.02)
                if "mask" in details:
                    mask = torch.roll(details["mask"][0].mean(0), (128, 128), (-2, -1))
                    axes[i, 3].imshow(mask.cpu(), vmin=0, vmax=1, cmap="magma")
                axes[i, 0].set_title(source, fontsize=7)
                for axis in axes[i]:
                    axis.axis("off")
        if panels:
            figure.suptitle(f"{label} · clean / output / absolute error (0–0.02) / Fourier mask")
            save_plot(figure, output / (label.lower().replace(" ", "_") + "_clean.png"))
        del model
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "clean_preservation_per_image.csv", index=False)
    summary = frame.drop(columns=["id", "source_id"]).groupby("model", sort=False).mean(numeric_only=True)
    summary["sources"] = frame.groupby("model").source_id.nunique()
    summary["worst_pixel_error"] = frame.groupby("model").max_pixel_error.max()
    summary.to_csv(output / "clean_preservation_summary.csv")
    paragraphs = [
        "PNG files of the same source were deduplicated at pixel level, and 10 independent clean validation sources were measured. In the PSNR implementation, 120 dB is the numerical upper bound. Exact results are also shown in the exact_identity field.",
        "MAE, MSE, SSIM and colour differences were computed from the clipped output, and the clipping ratio from channel values outside [0,1] before clipping. RGB deviations are signed channel means. Besides the summary means, it gives the largest pixel error per source.",
    ]
    if {"M2", OPT} <= set(summary.index):
        m2, hybrid = summary.loc["M2"], summary.loc[OPT]
        paragraphs.append(f"M2 MAE {m2.mae:.7f} and SSIM {m2.ssim:.6f}. Optimised hybrid MAE {hybrid.mae:.7f} and SSIM {hybrid.ssim:.6f}. MAE difference {hybrid.mae - m2.mae:+.7f}.")
    write_report(output / "clean_preservation_report.md", "Clean-image preservation", paragraphs)
    return frame, summary


def memory_snapshot(device):
    if device.type == "mps":
        return torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()
    return None, None


def latency_fields(seconds):
    ms = 1000 * np.asarray(seconds)
    return {"mean_ms": ms.mean(), "median_ms": np.median(ms), "p95_ms": np.percentile(ms, 95),
            "std_ms": ms.std(ddof=1) if len(ms) > 1 else 0.0, "measurements": len(ms)}


def clear_device(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


@torch.inference_mode()
def runtime_benchmark(paths, device, output, validation):
    output.mkdir(parents=True, exist_ok=True)
    dataset = MoireDataset(split="validation")
    samples = [dataset[i] for i in range(4)]
    rows, memory = [], []
    for label, model_path in paths.items():
        clear_device(device)
        model, epoch = load_model(model_path, device)
        archive = io.BytesIO()
        torch.save(model.state_dict(), archive)
        size = archive.tell()
        for batch in (1, 2, 4):
            x = torch.stack([sample["corrupted"] for sample in samples[:batch]]).to(device)
            for _ in range(20):
                model(x)
            synchronize_device(device)
            start_allocated, start_driver = memory_snapshot(device)
            durations, snapshots = [], []
            for _ in range(100):
                synchronize_device(device)
                start = time.perf_counter()
                prediction = model(x)
                synchronize_device(device)
                durations.append(time.perf_counter() - start)
                snapshots.append(memory_snapshot(device))
                del prediction
            e2e = []
            with tempfile.TemporaryDirectory(prefix="moirelab-e2e-") as temporary:
                destinations = [Path(temporary) / f"{i}.png" for i in range(batch)]
                for _ in range(10):
                    synchronize_device(device)
                    start = time.perf_counter()
                    loaded = [dataset[i] for i in range(batch)]
                    inputs = torch.stack([sample["corrupted"] for sample in loaded]).to(device)
                    target = torch.stack([sample["clean"] for sample in loaded])
                    predicted = model(inputs).clamp(0, 1).cpu()
                    batch_ssim(predicted, target)
                    for image, destination in zip(predicted, destinations):
                        data = (display_rgb(image) * 255).round().astype(np.uint8)
                        Image.fromarray(data).save(destination, format="PNG")
                    synchronize_device(device)
                    e2e.append(time.perf_counter() - start)
            rows.append({
                "model": label, "checkpoint": str(model_path), "epoch": epoch,
                "device": str(device), "dtype": "float32", "batch_size": batch,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "checkpoint_bytes": model_path.stat().st_size, "weights_only_bytes": size,
                "throughput_images_per_s": batch / np.mean(durations), "warmup": 20,
                "e2e_median_ms": 1000 * np.median(e2e), "e2e_mean_ms": 1000 * np.mean(e2e),
                "e2e_measurements": len(e2e), **latency_fields(durations), **training_stats(model_path),
            })
            memory.append({
                "model": label, "batch_size": batch, "device": str(device),
                "allocated_before_bytes": start_allocated, "driver_allocated_before_bytes": start_driver,
                "allocated_sampled_median_bytes": np.median([pair[0] for pair in snapshots]) if start_allocated is not None else None,
                "allocated_sampled_max_bytes": max(pair[0] for pair in snapshots) if start_allocated is not None else None,
                "driver_sampled_median_bytes": np.median([pair[1] for pair in snapshots]) if start_driver is not None else None,
                "driver_sampled_max_bytes": max(pair[1] for pair in snapshots) if start_driver is not None else None,
            })
            del x
        del model
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "runtime_benchmark.csv", index=False)
    pd.DataFrame(memory).to_csv(output / "memory_benchmark.csv", index=False)
    scores = validation.groupby("model").output_psnr.mean().rename("validation_psnr")
    efficiency = frame[frame.batch_size == 1].join(scores, on="model")
    efficiency.to_csv(output / "model_efficiency_summary.csv", index=False)
    if not {"M2", OPT, "M3 V3 Pilot"} <= set(paths):
        return frame
    for column, name in (("median_ms", "psnr_vs_latency"), ("parameters", "psnr_vs_parameters")):
        figure, axis = plt.subplots(figsize=(8, 5))
        for row in efficiency.itertuples():
            axis.scatter(getattr(row, column), row.validation_psnr, label=row.model)
        axis.set(xlabel=column, ylabel="Validation PSNR (dB)")
        axis.legend(fontsize=8)
        save_plot(figure, output / f"{name}.png")
    timings = efficiency.set_index("model")
    m2, hybrid, v3 = (timings.loc[name] for name in ("M2", OPT, "M3 V3 Pilot"))
    experiments = pd.read_csv(OUTPUT / "experiment_summary.csv")
    v2_pilot = experiments.query("experiment == 'E4' and status == 'measured'").iloc[0]
    v3_pilot = experiments.query("experiment == 'confidence_gate' and status == 'measured'").iloc[0]
    write_report(output / "runtime_report.md", "Model run time and memory", [
        "Float32, 256×256 RGB, batch 1/2/4, eval and inference mode. For each model and batch, 20 warm-up and 100 synchronised forward passes were measured. Pure model time excludes disk I/O, metrics and saving. A separate end-to-end measurement of 10 runs includes input/reference PNG decoding, device transfer, the model, CPU SSIM and encoding and writing the output PNG to a temporary file. Disk writes include the operating system cache.",
        "The MPS current and driver allocated values are instantaneous samples taken after the forward pass. The highest sample in the table does not represent the device's transient true peak memory. For the weight-only size, the model state_dict was serialised separately.",
        f"Batch-1 medians: M2 {m2.median_ms:.3f} ms, optimised V2 {hybrid.median_ms:.3f} ms, V3 {v3.median_ms:.3f} ms. V2's cost factor relative to M2 is {hybrid.median_ms/m2.median_ms:.2f}×, validation difference {hybrid.validation_psnr-m2.validation_psnr:+.4f} dB.",
        f"The equal-budget historical pilot trainings took {v2_pilot.runtime_seconds:.2f} s for V2/E4 and {v3_pilot.runtime_seconds:.2f} s for V3. These include the train and validation times of five epochs. The V3/V2 batch-1 inference ratio now measured on the same device is {v3.median_ms/hybrid.median_ms:.2f}×. V3 also performs spectral descriptor operations. Separate training sessions do not isolate the effect of the 30 extra parameters.",
    ])
    return frame


def custom_transform(real, imag, inverse):
    return ifft2d(real, imag, norm="ortho") if inverse else fft2d(real, imag, norm="ortho")


def native_transform(real, imag, inverse):
    operation = torch.fft.ifft2 if inverse else torch.fft.fft2
    result = operation(torch.complex(real, imag), norm="ortho")
    return result.real, result.imag


def pair_error(actual, expected):
    actual = torch.stack([value.detach().cpu() for value in actual])
    expected = torch.stack([value.detach().cpu() for value in expected])
    error = actual - expected
    return {"max_abs_error": error.abs().max().item(), "mean_abs_error": error.abs().mean().item(),
            "relative_l2_error": (error.norm() / expected.norm().clamp_min(1e-12)).item()}


def transform_gradient(outputs, inputs, cotangents):
    return torch.autograd.grad(outputs, inputs, grad_outputs=cotangents)


def fft_benchmark(device, output):
    output.mkdir(parents=True, exist_ok=True)
    accuracy, gradients, timings, memory = [], [], [], []
    devices = dict.fromkeys((torch.device("cpu"), device))
    for size in (32, 64, 128, 256, 512, 1024):
        generator = torch.Generator().manual_seed(42 + size)
        source = tuple(torch.randn(1, 1, size, size, generator=generator) for _ in range(2))
        weights = tuple(torch.randn(value.shape, generator=generator) for value in source)
        for inverse in (False, True):
            operation = "ifft2" if inverse else "fft2"
            baseline_inputs = tuple(value.detach().requires_grad_() for value in source)
            expected = native_transform(*baseline_inputs, inverse)
            reference = transform_gradient(expected, baseline_inputs, weights)
            for target in devices:
                for implementation, transform in (("custom", custom_transform), ("pytorch", native_transform)):
                    row = {"size": size, "operation": operation, "implementation": implementation,
                           "device": str(target), "dtype": "float32"}
                    try:
                        clear_device(target)
                        inputs = tuple(value.to(target).detach().requires_grad_() for value in source)
                        cotangents = tuple(value.to(target) for value in weights)
                        out = transform(*inputs, inverse)
                        reconstructed = transform(*out, not inverse)
                        e_in = sum(value.square().sum().item() for value in inputs)
                        e_out = sum(value.square().sum().item() for value in out)
                        errors = {**pair_error(out, expected), "round_trip_max_abs_error": pair_error(reconstructed, inputs)["max_abs_error"],
                                  "parseval_relative_error": abs(e_out - e_in) / e_in}
                        grad_errors = pair_error(transform_gradient(out, inputs, cotangents), reference)
                        del out, reconstructed
                        for _ in range(2):
                            transform_gradient(transform(*inputs, inverse), inputs, cotangents)
                        times = {"forward": [], "backward": [], "forward_backward": []}
                        pre = memory_snapshot(target)
                        rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if target.type == "cpu" else None
                        samples = []
                        for _ in range(5 if size <= 256 else 3):
                            synchronize_device(target)
                            start = time.perf_counter()
                            out = transform(*inputs, inverse)
                            synchronize_device(target)
                            forward_end = time.perf_counter()
                            samples.append(memory_snapshot(target))
                            backward_start = time.perf_counter()
                            transform_gradient(out, inputs, cotangents)
                            synchronize_device(target)
                            backward_end = time.perf_counter()
                            samples.append(memory_snapshot(target))
                            times["forward"].append(forward_end - start)
                            times["backward"].append(backward_end - backward_start)
                            times["forward_backward"].append((forward_end - start) + (backward_end - backward_start))
                            del out
                        accuracy.append({**row, "status": "measured", **errors})
                        gradients.append({**row, "status": "measured", **grad_errors})
                        for label, samples_seconds in times.items():
                            timings.append({**row, "status": "measured", "phase": label, **latency_fields(samples_seconds)})
                        memory.append({**row, "status": "measured", "allocated_before_bytes": pre[0], "driver_before_bytes": pre[1],
                                       "allocated_max_snapshot_bytes": max(pair[0] for pair in samples) if pre[0] is not None else None,
                                       "driver_max_snapshot_bytes": max(pair[1] for pair in samples) if pre[1] is not None else None,
                                       "cpu_process_rss_highwater_before": rss_before,
                                       "cpu_process_rss_highwater_after": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if rss_before is not None else None})
                    except (MemoryError, NotImplementedError, RuntimeError) as error:
                        message = str(error)
                        unsupported = target.type == "mps" and implementation == "pytorch"
                        oom = isinstance(error, MemoryError) or "out of memory" in message.lower()
                        if not unsupported and not oom:
                            raise
                        for collection in (accuracy, gradients, timings, memory):
                            collection.append({**row, "status": "skipped", "reason": message})
    for group, filename in ((accuracy, "fft_accuracy"), (gradients, "fft_gradient_accuracy"),
                            (timings, "fft_runtime"), (memory, "fft_memory")):
        pd.DataFrame(group).to_csv(output / f"{filename}.csv", index=False)
    correct = pd.DataFrame(accuracy).query("implementation == 'custom' and status == 'measured'")
    derivatives = pd.DataFrame(gradients).query("implementation == 'custom' and status == 'measured'")
    write_report(output / "fft_benchmark_report.md", "Custom FFT/IFFT accuracy and cost", [
        "32–1024 squares, one sample and one complex channel, float32, orthonormal normalisation. Native CPU FFT/IFFT is the numerical reference for the same inputs. Forward and backward times were measured separately and synchronised on each device. The forward time includes building the autograd graph. Gradients were measured with the same real and imaginary cotangents.",
        f"For the measured custom operations: largest absolute error {correct.max_abs_error.max():.3g}, largest relative L2 error {correct.relative_l2_error.max():.3g}, largest round-trip error {correct.round_trip_max_abs_error.max():.3g}, Parseval relative error {correct.parseval_relative_error.max():.3g} and gradient relative error {derivatives.relative_l2_error.max():.3g}.",
        "The MPS memory rows are the allocated and driver snapshot values after the forward and backward passes. On the CPU side, the macOS process RSS high-water value is reported in bytes. This value covers the whole process lifetime and is not a peak measurement of a single FFT operation. The reasons for skipped cells are in the CSV files. No speed-ups were computed from times on different devices.",
    ])
    return correct, derivatives


@torch.inference_mode()
def interleaved_batch_one(paths, device, output, gamma=1.0):
    """Check latency-sensitive conclusions without measuring arms in long blocks."""
    x = MoireDataset(split="validation")[0]["corrupted"][None].to(device)
    names = ["M2", OPT, "M3 V3 Pilot"]
    models = {name: load_model(paths[name], device)[0] for name in names}

    def predict(name):
        model = models[name]
        if name == OPT and gamma != 1.0:
            _, details = model(x, return_details=True)
            return details["fourier_restored"] - gamma * details["spatial_residual"]
        return model(x)

    for _ in range(20):
        for name in names:
            predict(name)
    durations = {name: [] for name in names}
    for i in range(100):
        cycle = i % len(names)
        for name in names[cycle:] + names[:cycle]:
            synchronize_device(device)
            start = time.perf_counter()
            prediction = predict(name)
            synchronize_device(device)
            durations[name].append(time.perf_counter() - start)
            del prediction
    frame = pd.DataFrame([{
        "model": name, "batch_size": 1, "device": str(device), "warmup": 20,
        "gamma": gamma if name == OPT else None, **latency_fields(times),
    } for name, times in durations.items()]).set_index("model")
    frame.to_csv(output / "interleaved_batch1_check.csv")
    return frame
