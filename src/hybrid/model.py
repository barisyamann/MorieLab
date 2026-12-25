"""Method 3: Hybrid Fourier-CNN (final model, E4).

An image-specific, learnable frequency mask is placed in front of the CNN (src/cnn/model.py, with the
deep texture network):

    x --our FFT--> X --FrequencyCNN(log|X|)--> mask m in (0,1) --> X*m --IFFT--> x'
    output = tone(x') + TextureNet(x', tone(x'), g)

The mask is made Hermitian-symmetric (the output stays real) and the DC coefficient is protected (mean
brightness does not change). All transforms use the differentiable radix-2 FFT in src/hybrid/custom_fft.py
(torch.fft is not used), so the loss backpropagates all the way to the network that predicts the mask.
"""
from __future__ import annotations

from ..cnn.model import MoireCNN
from .learnable_fourier import LearnableFourierFilter


class HybridFourierCNN(MoireCNN):
    def __init__(self, features=56, knots=16, tex_depth=3, fourier_features=16, fourier_init_bias=-4.0):
        super().__init__(features, knots, tex_depth)
        self.fourier = LearnableFourierFilter(3, fourier_features, initial_bias=fourier_init_bias)
        self.fourier_bypass = False   # True -> the filter is skipped (ablation: how much does the mask contribute?)
        self.last_filtered = None     # filtered image of the last forward pass (for the auxiliary loss)
        self.last_mask = None         # learned mask of the last forward pass [B,3,H,W], in FFT order

    def prefilter(self, x):
        if self.fourier_bypass:
            return x
        H, W = x.shape[-2:]
        if (H & (H - 1)) or (W & (W - 1)):
            raise ValueError(f"radix-2 FFT needs power-of-two sides, got: {H}x{W}")
        x, det = self.fourier(x.float(), return_details=True)
        self.last_filtered, self.last_mask = x, det["mask"]
        return x
