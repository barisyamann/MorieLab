
import torch
import torch.nn as nn

from .hybrid_model import HybridMoireModel


class MultiScaleResidualBlock(nn.Module):

    def __init__(self, channels=32, dilation=True, learned_fusion=True):
        super().__init__()

        self.learned_fusion = learned_fusion
        self.branches = nn.ModuleList([
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation
            )
            for dilation in ((1, 2, 4) if dilation else (1, 1, 1))
        ])

        self.activation = nn.ReLU(
            inplace=False
        )

        self.fusion = nn.Conv2d(
            channels * 3,
            channels,
            kernel_size=1
        )
        self.fusion.requires_grad_(learned_fusion)

    def forward(self, x):

        features = [
            self.activation(branch(x))
            for branch in self.branches
        ]

        fused = (
            self.fusion(torch.cat(features, dim=1))
            if self.learned_fusion else torch.stack(features).mean(0)
        )

        return x + fused


class GatedSpatialRefinementCNN(nn.Module):

    def __init__(
        self,
        image_channels=3,
        features=16,
        num_blocks=3,
        max_correction=0.1,
        *,
        residual_guidance=True,
        adaptive_gate=True,
        dilation=True,
        learned_fusion=True,
    ):
        super().__init__()

        if max_correction <= 0:

            raise ValueError(
                "max_correction must be positive."
            )

        self.image_channels = image_channels

        self.max_correction = max_correction
        self.residual_guidance = residual_guidance
        self.adaptive_gate = adaptive_gate

        self.input_conv = nn.Sequential(

            nn.Conv2d(
                image_channels * 3,
                features,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=False)
        )

        self.multiscale_blocks = nn.Sequential(
            *[
                MultiScaleResidualBlock(features, dilation=dilation, learned_fusion=learned_fusion)
                for _ in range(num_blocks)
            ]
        )

        self.residual_head = nn.Conv2d(
            features,
            image_channels,
            kernel_size=3,
            padding=1
        )

        self.gate_head = nn.Conv2d(
            features,
            image_channels,
            kernel_size=3,
            padding=1
        )

        self.gate_head.requires_grad_(adaptive_gate)
        self.initialize_weights()

    def initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_in",
                    nonlinearity="relu"
                )

                if module.bias is not None:

                    nn.init.zeros_(
                        module.bias
                    )

        # Initial correction is exactly zero.
        nn.init.zeros_(
            self.residual_head.weight
        )

        nn.init.zeros_(
            self.residual_head.bias
        )

        # Initial gate approximately 0.269.
        nn.init.zeros_(
            self.gate_head.weight
        )

        nn.init.constant_(
            self.gate_head.bias,
            -1.0
        )

    def forward(
        self,
        combined,
        return_details=False,
        gate_bias=None,
    ):

        channels = self.image_channels

        if combined.shape[1] != channels * 2:

            raise ValueError(
                "Expected original and restored "
                "images concatenated along channels."
            )

        corrupted = combined[:, :channels]

        fourier_restored = combined[:, channels:]

        # Removed spectral component.
        removed_pattern = (
            corrupted - fourier_restored
        )

        guided_input = torch.cat(
            [
                corrupted,
                fourier_restored,
                removed_pattern if self.residual_guidance else torch.zeros_like(removed_pattern)
            ],
            dim=1
        )

        features = self.input_conv(
            guided_input
        )

        features = self.multiscale_blocks(
            features
        )

        raw_residual = self.residual_head(
            features
        )

        bounded_residual = torch.tanh(
            raw_residual
        )

        if self.adaptive_gate:
            logits = self.gate_head(features)
            if gate_bias is not None:
                logits = logits + gate_bias
            gate = torch.sigmoid(logits)
        else:
            gate = torch.full_like(bounded_residual, 0.26894142137)

        correction = (
            self.max_correction
            * gate
            * bounded_residual
        )

        if return_details:

            return correction, {
                "gate": gate,
                "raw_residual": raw_residual,
                "bounded_residual": bounded_residual,
                "removed_pattern": removed_pattern
            }

        return correction


class HybridMoireModelV2(HybridMoireModel):
    requires_fourier_details = False

    def __init__(
        self,
        in_channels=3,
        frequency_features=16,
        spatial_features=16,
        spatial_blocks=3,
        protect_dc_component=True,
        frequency_initial_bias=-6.9,
        freeze_fourier=True,
        max_correction=0.1,
        *,
        residual_guidance=True,
        adaptive_gate=True,
        dilation=True,
        learned_fusion=True,
    ):

        super().__init__(
            in_channels=in_channels,
            frequency_features=frequency_features,
            spatial_features=spatial_features,
            spatial_blocks=spatial_blocks,
            protect_dc_component=protect_dc_component,
            frequency_initial_bias=frequency_initial_bias,
            freeze_fourier=freeze_fourier
        )

        self.spatial_branch = (
            GatedSpatialRefinementCNN(
                image_channels=in_channels,
                features=spatial_features,
                num_blocks=spatial_blocks,
                max_correction=max_correction,
                residual_guidance=residual_guidance,
                adaptive_gate=adaptive_gate,
                dilation=dilation,
                learned_fusion=learned_fusion,
            )
        )

    def refine(self, combined, fourier_details, return_details):
        return self.spatial_branch(combined, return_details=return_details)

    def forward(self, x, return_details=False):

        if x.ndim != 4:

            raise ValueError(
                "Expected [B, C, H, W] input."
            )

        if x.shape[1] != self.in_channels:

            raise ValueError(
                "Incorrect input channel count."
            )

        fourier_with_details = return_details or self.requires_fourier_details
        if self.freeze_fourier:

            with torch.no_grad():

                fourier_result = (
                    self.fourier_branch(
                        x,
                        return_details=fourier_with_details
                    )
                )

        else:

            fourier_result = self.fourier_branch(
                x,
                return_details=fourier_with_details
            )

        fourier_details = None
        if fourier_with_details:

            fourier_restored, fourier_details = (
                fourier_result
            )

        else:

            fourier_restored = fourier_result

        combined = torch.cat(
            [x, fourier_restored],
            dim=1
        )

        spatial_result = self.refine(combined, fourier_details, return_details)
        if return_details:
            correction, spatial_details = spatial_result
        else:
            correction = spatial_result

        restored = (
            fourier_restored - correction
        )

        if return_details:

            return restored, {
                "fourier_restored": fourier_restored,
                "spatial_residual": correction,
                "mask": fourier_details["mask"],
                "imaginary_output": (
                    fourier_details["imaginary_output"]
                ),
                **spatial_details
            }

        return restored
