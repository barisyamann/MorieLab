
import torch
import torch.nn as nn

from transforms.custom_fft import (
    fft2d,
    ifft2d,
    fftshift2d,
    log_magnitude
)


def enforce_conjugate_symmetry(mask):

    height, width = mask.shape[-2:]

    row_indices = (
        -torch.arange(
            height,
            device=mask.device
        )
    ) % height

    col_indices = (
        -torch.arange(
            width,
            device=mask.device
        )
    ) % width

    conjugate_mask = (
        mask.index_select(-2, row_indices)
            .index_select(-1, col_indices)
    )

    return 0.5 * (
        mask + conjugate_mask
    )


def protect_dc(mask):

    height, width = mask.shape[-2:]

    rows = torch.arange(
        height,
        device=mask.device
    )

    cols = torch.arange(
        width,
        device=mask.device
    )

    dc_positions = (
        (rows[:, None] == 0)
        & (cols[None, :] == 0)
    )

    return torch.where(
        dc_positions,
        torch.ones_like(mask),
        mask
    )


class FrequencyCNN(nn.Module):

    def __init__(
        self,
        in_channels=3,
        features=16,
        initial_bias=-6.9
    ):
        super().__init__()

        self.feature_extractor = nn.Sequential(

            nn.Conv2d(
                in_channels,
                features,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                features,
                features,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                features,
                features,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True)
        )

        self.output_conv = nn.Conv2d(
            features,
            in_channels,
            kernel_size=3,
            padding=1
        )

        self.initialize_weights(initial_bias)

    def initialize_weights(self, initial_bias):

        for module in self.feature_extractor.modules():

            if isinstance(module, nn.Conv2d):

                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_in",
                    nonlinearity="relu"
                )

                nn.init.zeros_(module.bias)

        nn.init.normal_(
            self.output_conv.weight,
            mean=0.0,
            std=1e-3
        )

        nn.init.constant_(
            self.output_conv.bias,
            initial_bias
        )

    def forward(self, spectrum):

        features = self.feature_extractor(
            spectrum
        )

        logits = self.output_conv(
            features
        )

        # Near-identity initialization.
        # Equivalent to 1 - sigmoid(logits).
        mask = torch.sigmoid(-logits)

        return mask


class LearnableFourierFilter(nn.Module):

    def __init__(
        self,
        in_channels=3,
        features=16,
        protect_dc_component=True,
        initial_bias=-6.9
    ):
        super().__init__()

        self.in_channels = in_channels

        self.protect_dc_component = (
            protect_dc_component
        )

        self.frequency_cnn = FrequencyCNN(
            in_channels=in_channels,
            features=features,
            initial_bias=initial_bias
        )

    def predict_mask(self, real, imag):

        # Center the spectrum for CNN processing.
        shifted_real, shifted_imag = fftshift2d(
            real,
            imag
        )

        spectrum = log_magnitude(
            shifted_real,
            shifted_imag
        )

        centered_mask = self.frequency_cnn(
            spectrum
        )

        # Return to unshifted FFT coordinates.
        height, width = centered_mask.shape[-2:]

        mask = torch.roll(
            centered_mask,
            shifts=(
                -(height // 2),
                -(width // 2)
            ),
            dims=(-2, -1)
        )

        # Preserve Hermitian symmetry.
        mask = enforce_conjugate_symmetry(
            mask
        )

        if self.protect_dc_component:

            mask = protect_dc(mask)

        return mask

    @staticmethod
    def apply_mask(real, imag, mask):

        filtered_real = real * mask

        filtered_imag = imag * mask

        restored_real, restored_imag = ifft2d(
            filtered_real,
            filtered_imag,
            norm="ortho"
        )

        return restored_real, restored_imag

    def forward(self, x, return_details=False):

        if x.ndim != 4:

            raise ValueError(
                "Expected input shape [B, C, H, W]."
            )

        if x.shape[1] != self.in_channels:

            raise ValueError(
                "Incorrect input channel count."
            )

        real, imag = fft2d(
            x,
            norm="ortho"
        )

        mask = self.predict_mask(
            real,
            imag
        )

        restored, imaginary_output = (
            self.apply_mask(
                real,
                imag,
                mask
            )
        )

        if return_details:

            return restored, {
                "mask": mask,
                "fft_real": real,
                "fft_imag": imag,
                "filtered_real": real * mask,
                "filtered_imag": imag * mask,
                "imaginary_output": imaginary_output
            }

        return restored
