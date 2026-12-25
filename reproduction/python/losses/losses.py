
import torch
import torch.nn as nn
import torch.nn.functional as F


class RestorationLoss(nn.Module):

    def __init__(
        self,
        pixel_weight=1.0,
        frequency_weight=0.0,
        identity_weight=0.0,
        *,
        allow_zero_weights=False
    ):
        super().__init__()

        weights = [
            pixel_weight,
            frequency_weight,
            identity_weight
        ]

        if any(w < 0 for w in weights):
            raise ValueError(
                "Loss weights must be non-negative."
            )

        if sum(weights) == 0 and not allow_zero_weights:
            raise ValueError(
                "At least one loss must be active."
            )

        self.pixel_weight = pixel_weight
        self.frequency_weight = frequency_weight
        self.identity_weight = identity_weight

    @staticmethod
    def pixel_loss(prediction, target):

        return F.l1_loss(prediction, target)

    @staticmethod
    def frequency_loss(prediction, target):

        # CPU fallback for complex FFT on MPS.
        # Device transfer preserves autograd.
        if prediction.device.type == "mps":

            prediction = prediction.to("cpu")
            target = target.to("cpu")

        pred_fft = torch.fft.fft2(
            prediction,
            dim=(-2, -1),
            norm="ortho"
        )

        target_fft = torch.fft.fft2(
            target,
            dim=(-2, -1),
            norm="ortho"
        )

        pred_magnitude = torch.log1p(
            torch.abs(pred_fft)
        )

        target_magnitude = torch.log1p(
            torch.abs(target_fft)
        )

        return F.l1_loss(
            pred_magnitude,
            target_magnitude
        )

    def forward(
        self,
        prediction,
        target,
        identity_prediction=None
    ):

        if prediction.shape != target.shape:
            raise ValueError("Shape mismatch.")

        pixel = self.pixel_loss(
            prediction,
            target
        )

        frequency = prediction.new_zeros(())
        identity = prediction.new_zeros(())

        if self.frequency_weight > 0:

            frequency = self.frequency_loss(
                prediction,
                target
            ).to(prediction.device)

        if self.identity_weight > 0:

            if identity_prediction is None:

                raise ValueError(
                    "Identity prediction required."
                )

            if identity_prediction.shape != target.shape:
                raise ValueError(
                    "Identity shape mismatch."
                )

            identity = self.pixel_loss(
                identity_prediction,
                target
            )

        total = (
            self.pixel_weight * pixel
            + self.frequency_weight * frequency
            + self.identity_weight * identity
        )

        components = {
            "total": total.detach(),
            "pixel": pixel.detach(),
            "frequency": frequency.detach(),
            "identity": identity.detach()
        }

        return total, components
