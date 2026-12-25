
import torch
import torch.nn as nn

from .residual_cnn import ResidualBlock
from .learnable_fourier import LearnableFourierFilter


class SpatialRefinementCNN(nn.Module):

    def __init__(
        self,
        in_channels=6,
        out_channels=3,
        features=32,
        num_blocks=3
    ):
        super().__init__()

        self.input_conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                features,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True)
        )

        self.residual_blocks = nn.Sequential(
            *[
                ResidualBlock(features)
                for _ in range(num_blocks)
            ]
        )

        self.output_conv = nn.Conv2d(
            features,
            out_channels,
            kernel_size=3,
            padding=1
        )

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
                    nn.init.zeros_(module.bias)

        # Exact identity refinement at initialization.
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, x):

        features = self.input_conv(x)

        features = self.residual_blocks(
            features
        )

        return self.output_conv(features)


class HybridMoireModel(nn.Module):

    def __init__(
        self,
        in_channels=3,
        frequency_features=16,
        spatial_features=32,
        spatial_blocks=3,
        protect_dc_component=True,
        frequency_initial_bias=-6.9,
        freeze_fourier=True
    ):
        super().__init__()

        self.in_channels = in_channels

        self.fourier_branch = LearnableFourierFilter(
            in_channels=in_channels,
            features=frequency_features,
            protect_dc_component=protect_dc_component,
            initial_bias=frequency_initial_bias
        )

        self.spatial_branch = SpatialRefinementCNN(
            in_channels=in_channels * 2,
            out_channels=in_channels,
            features=spatial_features,
            num_blocks=spatial_blocks
        )

        self.freeze_fourier = False

        self.set_fourier_frozen(
            freeze_fourier
        )

    def load_pretrained_fourier(self, checkpoint_path):

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint.get("model_name") != "m2":

            raise ValueError(
                "Expected an M2 checkpoint."
            )

        config = checkpoint.get("config", {})

        if (
            "protect_dc_component" in config
            and config["protect_dc_component"]
            != self.fourier_branch.protect_dc_component
        ):
            raise ValueError(
                "DC protection configuration mismatch."
            )

        self.fourier_branch.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.set_fourier_frozen(
            self.freeze_fourier
        )

    def set_fourier_frozen(self, frozen=True):

        self.freeze_fourier = frozen

        for parameter in self.fourier_branch.parameters():

            parameter.requires_grad_(not frozen)

        if frozen:
            self.fourier_branch.eval()
        else:
            self.fourier_branch.train(self.training)

    def train(self, mode=True):

        super().train(mode)

        if self.freeze_fourier:

            self.fourier_branch.eval()

        return self

    def forward(self, x, return_details=False):

        if x.ndim != 4:

            raise ValueError(
                "Expected [B, C, H, W] input."
            )

        if x.shape[1] != self.in_channels:

            raise ValueError(
                "Incorrect input channel count."
            )

        # Fourier restoration.
        if self.freeze_fourier:

            with torch.no_grad():

                fourier_restored = self.fourier_branch(
                    x,
                    return_details=return_details
                )

        else:

            fourier_restored = self.fourier_branch(
                x,
                return_details=return_details
            )

        if return_details:

            fourier_restored, fourier_details = (
                fourier_restored
            )

        # Concatenate original and Fourier-restored image.
        combined = torch.cat(
            [x, fourier_restored],
            dim=1
        )

        # Predict spatial correction.
        residual = self.spatial_branch(
            combined
        )

        restored = fourier_restored - residual

        if return_details:

            return restored, {
                "fourier_restored": fourier_restored,
                "spatial_residual": residual,
                "mask": fourier_details["mask"],
                "imaginary_output": (
                    fourier_details["imaginary_output"]
                )
            }

        return restored
