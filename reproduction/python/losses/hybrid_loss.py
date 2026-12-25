import math

import torch.nn.functional as F

from .losses import RestorationLoss


def per_image_mse(prediction, target):
    error = (prediction - target).square()
    return error.reshape(error.shape[0], -1).mean(1) if error.ndim else error.reshape(1)


class HybridRestorationLoss(RestorationLoss):
    def __init__(
        self,
        pixel_weight=1.0,
        frequency_weight=0.0,
        identity_weight=0.0,
        mse_weight=5.0,
        correction_weight=0.05,
        log_mse_weight=0.0,
        preservation_weight=0.0,
        loss_epsilon=1e-6,
    ):
        super().__init__(
            pixel_weight, frequency_weight, identity_weight, allow_zero_weights=True
        )
        weights = (
            pixel_weight, frequency_weight, identity_weight, mse_weight,
            correction_weight, log_mse_weight, preservation_weight,
        )
        if any(not math.isfinite(weight) or weight < 0 for weight in weights) or not any(weights):
            raise ValueError("Loss weights must be finite and non-negative with at least one active.")
        if not math.isfinite(loss_epsilon) or loss_epsilon <= 0:
            raise ValueError("Loss epsilon must be finite and positive.")
        self.mse_weight = mse_weight
        self.correction_weight = correction_weight
        self.log_mse_weight = log_mse_weight
        self.preservation_weight = preservation_weight
        self.loss_epsilon = loss_epsilon

    def forward(
        self, prediction, target, identity_prediction=None, correction=None,
        baseline_prediction=None,
    ):
        base_loss, components = super().forward(prediction, target, identity_prediction)
        mse = F.mse_loss(prediction, target)
        zero = prediction.new_zeros(())
        if correction is None and self.correction_weight > 0:
            raise ValueError("Correction tensor is required.")
        correction_loss = correction.abs().mean() if correction is not None else zero
        log_mse = preservation = zero
        if self.log_mse_weight or self.preservation_weight:
            image_mse = per_image_mse(prediction, target)
            log_errors = (image_mse + self.loss_epsilon).log()
            if self.log_mse_weight:
                log_mse = log_errors.mean()
            if self.preservation_weight:
                if baseline_prediction is None or baseline_prediction.shape != target.shape:
                    raise ValueError("Matching baseline prediction is required.")
                baseline_mse = per_image_mse(baseline_prediction.detach(), target)
                log_baseline = (baseline_mse + self.loss_epsilon).log()
                preservation = (log_errors - log_baseline).relu().mean()
        total = (
            base_loss + self.mse_weight * mse + self.correction_weight * correction_loss
            + self.log_mse_weight * log_mse + self.preservation_weight * preservation
        )
        components.update(
            total=total.detach(), mse=mse.detach(), correction=correction_loss.detach(),
            log_mse=log_mse.detach(), preservation=preservation.detach(),
        )
        return total, components
