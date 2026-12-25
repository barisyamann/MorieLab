"""M3 V2 refinement with an image-level Fourier confidence input to its gate."""
import torch
from torch import nn

from .hybrid_v2 import HybridMoireModelV2


class HybridMoireModelV3(HybridMoireModelV2):
    requires_fourier_details = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Preserve the parent initialization and subsequent CPU augmentation RNG.
        with torch.random.fork_rng(devices=[]):
            self.spatial_branch.confidence = nn.Linear(3 * self.in_channels, self.in_channels)
        nn.init.zeros_(self.spatial_branch.confidence.weight)
        nn.init.zeros_(self.spatial_branch.confidence.bias)
        self.spatial_branch.confidence.requires_grad_(self.spatial_branch.adaptive_gate)

    def refine(self, combined, fourier_details, return_details):
        if not self.spatial_branch.adaptive_gate:
            return super().refine(combined, fourier_details, return_details)

        mask = fourier_details["mask"]
        attenuation = 1 - mask
        real = fourier_details["fft_real"]
        imag = fourier_details["fft_imag"]
        removed_power = ((real.square() + imag.square()) * attenuation.square()).flatten(2)
        total_power = removed_power.sum(2)
        rms = removed_power.mean(2).clamp_min(1e-12).sqrt()
        concentration = removed_power.amax(2) / total_power.clamp_min(1e-12)
        mean_attenuation = attenuation.flatten(2).mean(2)
        descriptors = torch.cat((torch.log1p(32 * rms), concentration, mean_attenuation), dim=1)
        gate_bias = self.spatial_branch.confidence(descriptors)[:, :, None, None]
        result = self.spatial_branch(combined, return_details=return_details, gate_bias=gate_bias)
        if return_details:
            result[1]["spectral_gate_bias"] = gate_bias
        return result
