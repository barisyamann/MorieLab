
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):

    def __init__(self, channels=32):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):

        residual = self.conv1(x)
        residual = self.relu(residual)
        residual = self.conv2(residual)

        return x + residual


class ResidualCNN(nn.Module):

    def __init__(
        self,
        in_channels=3,
        features=32,
        num_blocks=4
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
            in_channels,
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

        # Start close to an identity restoration
        nn.init.normal_(
            self.output_conv.weight,
            mean=0.0,
            std=1e-4
        )

        nn.init.zeros_(self.output_conv.bias)

    def predict_residual(self, x):

        features = self.input_conv(x)

        features = self.residual_blocks(features)

        residual = self.output_conv(features)

        return residual

    def forward(self, x):

        residual = self.predict_residual(x)

        restored = x - residual

        return restored
