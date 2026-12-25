
import numpy as np
import torch

from skimage.metrics import structural_similarity


@torch.no_grad()
def batch_mse(prediction, target):

    prediction = prediction.clamp(0.0, 1.0)

    error = (prediction - target).square()

    return error.flatten(1).mean(dim=1)


@torch.no_grad()
def batch_psnr(prediction, target):

    mse = batch_mse(prediction, target)

    # Numerical ceiling: 120 dB
    return -10.0 * torch.log10(
        mse.clamp_min(1e-12)
    )


@torch.no_grad()
def batch_ssim(prediction, target):

    prediction = (
        prediction.clamp(0.0, 1.0)
        .detach()
        .cpu()
        .permute(0, 2, 3, 1)
        .numpy()
    )

    target = (
        target.detach()
        .cpu()
        .permute(0, 2, 3, 1)
        .numpy()
    )

    scores = []

    for pred_image, target_image in zip(
        prediction,
        target
    ):

        score = structural_similarity(
            target_image,
            pred_image,
            data_range=1.0,
            channel_axis=-1,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False
        )

        scores.append(float(score))

    return np.asarray(
        scores,
        dtype=np.float64
    )


@torch.no_grad()
def calculate_batch_metrics(
    corrupted,
    restored,
    clean,
    calculate_ssim=True
):

    input_psnr = batch_psnr(
        corrupted, clean
    ).cpu().numpy()

    output_psnr = batch_psnr(
        restored, clean
    ).cpu().numpy()

    input_mse = batch_mse(
        corrupted, clean
    ).cpu().numpy()

    output_mse = batch_mse(
        restored, clean
    ).cpu().numpy()

    metrics = {
        "input_psnr": input_psnr,
        "output_psnr": output_psnr,
        "delta_psnr": output_psnr - input_psnr,
        "input_mse": input_mse,
        "output_mse": output_mse
    }

    if calculate_ssim:

        input_ssim = batch_ssim(
            corrupted, clean
        )

        output_ssim = batch_ssim(
            restored, clean
        )

        metrics["input_ssim"] = input_ssim

        metrics["output_ssim"] = output_ssim

        metrics["delta_ssim"] = (
            output_ssim - input_ssim
        )

    return metrics
