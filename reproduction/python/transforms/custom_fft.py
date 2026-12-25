
import math

from functools import lru_cache

import torch


# =====================================================
# Utility Functions
# =====================================================

def is_power_of_two(n):

    return n > 0 and (n & (n - 1)) == 0


# The CPU cache is shared between inference and gradient-tracked calls.
@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _bit_reversal_indices(n):

    if not is_power_of_two(n):

        raise ValueError(
            f"FFT size must be a power of two: {n}"
        )

    bits = n.bit_length() - 1

    indices = torch.arange(
        n,
        dtype=torch.long
    )

    reversed_indices = torch.zeros_like(
        indices
    )

    for _ in range(bits):

        reversed_indices = (
            (reversed_indices << 1)
            | (indices & 1)
        )

        indices = indices >> 1

    return reversed_indices


def complex_multiply(ar, ai, br, bi):

    real = ar * br - ai * bi

    imag = ar * bi + ai * br

    return real, imag


# =====================================================
# Differentiable 1D FFT
# =====================================================

def fft1d(
    real,
    imag=None,
    dim=-1,
    inverse=False,
    norm="ortho"
):

    if real.dtype not in (
        torch.float32,
        torch.float64
    ):

        raise TypeError(
            "FFT requires float32 or float64."
        )

    if imag is None:

        imag = torch.zeros_like(real)

    if real.shape != imag.shape:

        raise ValueError(
            "Real and imaginary shape mismatch."
        )

    if (
        real.device != imag.device
        or real.dtype != imag.dtype
    ):

        raise ValueError(
            "Real and imaginary tensors must "
            "have the same dtype and device."
        )

    if norm not in (
        "backward",
        "forward",
        "ortho"
    ):

        raise ValueError(
            f"Invalid normalization: {norm}"
        )

    # Move FFT dimension to the last axis.
    real = real.movedim(dim, -1)
    imag = imag.movedim(dim, -1)

    n = real.shape[-1]

    if not is_power_of_two(n):

        raise ValueError(
            f"FFT size must be a power of two: {n}"
        )

    # -------------------------------------------------
    # Bit Reversal
    # -------------------------------------------------

    indices = _bit_reversal_indices(n).to(
        real.device
    )

    real = real.index_select(
        -1, indices
    )

    imag = imag.index_select(
        -1, indices
    )

    sign = 1.0 if inverse else -1.0

    # -------------------------------------------------
    # Iterative Radix-2 Butterfly
    # -------------------------------------------------

    stage_size = 2

    while stage_size <= n:

        half_size = stage_size // 2

        k = torch.arange(
            half_size,
            dtype=real.dtype,
            device=real.device
        )

        angles = (
            sign
            * 2.0
            * math.pi
            * k
            / stage_size
        )

        # Twiddle factors
        twiddle_real = torch.cos(angles)

        twiddle_imag = torch.sin(angles)

        # Group tensor elements.
        group_shape = (
            *real.shape[:-1],
            n // stage_size,
            stage_size
        )

        grouped_real = real.reshape(
            group_shape
        )

        grouped_imag = imag.reshape(
            group_shape
        )

        # First half
        ar = grouped_real[..., :half_size]

        ai = grouped_imag[..., :half_size]

        # Second half
        br = grouped_real[..., half_size:]

        bi = grouped_imag[..., half_size:]

        # Complex multiplication: W * B
        tr, ti = complex_multiply(
            br,
            bi,
            twiddle_real,
            twiddle_imag
        )

        # Butterfly operation
        upper_real = ar + tr

        upper_imag = ai + ti

        lower_real = ar - tr

        lower_imag = ai - ti

        # Merge butterfly outputs.
        real = torch.cat(
            [upper_real, lower_real],
            dim=-1
        ).reshape(
            *real.shape[:-1], n
        )

        imag = torch.cat(
            [upper_imag, lower_imag],
            dim=-1
        ).reshape(
            *imag.shape[:-1], n
        )

        stage_size *= 2

    # -------------------------------------------------
    # Normalization
    # -------------------------------------------------

    scale = 1.0

    if norm == "ortho":

        scale = 1.0 / math.sqrt(n)

    elif norm == "backward" and inverse:

        scale = 1.0 / n

    elif norm == "forward" and not inverse:

        scale = 1.0 / n

    real = real * scale

    imag = imag * scale

    # Restore original dimension order.
    real = real.movedim(-1, dim)

    imag = imag.movedim(-1, dim)

    return real, imag


# =====================================================
# Differentiable 1D Inverse FFT
# =====================================================

def ifft1d(
    real,
    imag,
    dim=-1,
    norm="ortho"
):

    return fft1d(
        real,
        imag,
        dim=dim,
        inverse=True,
        norm=norm
    )


# =====================================================
# Differentiable 2D FFT
# =====================================================

def fft2d(
    real,
    imag=None,
    norm="ortho"
):

    if real.ndim < 2:

        raise ValueError(
            "FFT2D requires at least two dimensions."
        )

    # Row-wise FFT
    real, imag = fft1d(
        real,
        imag,
        dim=-1,
        inverse=False,
        norm=norm
    )

    # Column-wise FFT
    real, imag = fft1d(
        real,
        imag,
        dim=-2,
        inverse=False,
        norm=norm
    )

    return real, imag


# =====================================================
# Differentiable 2D Inverse FFT
# =====================================================

def ifft2d(
    real,
    imag,
    norm="ortho"
):

    if real.ndim < 2:

        raise ValueError(
            "IFFT2D requires at least two dimensions."
        )

    # Inverse row transform
    real, imag = ifft1d(
        real,
        imag,
        dim=-1,
        norm=norm
    )

    # Inverse column transform
    real, imag = ifft1d(
        real,
        imag,
        dim=-2,
        norm=norm
    )

    return real, imag


# =====================================================
# Spectral Analysis Functions
# =====================================================

def spectral_magnitude(
    real,
    imag,
    eps=1e-12
):

    return torch.sqrt(
        real.square()
        + imag.square()
        + eps
    )


def log_magnitude(
    real,
    imag,
    eps=1e-12
):

    magnitude = spectral_magnitude(
        real,
        imag,
        eps=eps
    )

    return torch.log1p(magnitude)


# =====================================================
# FFT Shift
# =====================================================

def fftshift2d(real, imag):

    shifts = (
        real.shape[-2] // 2,
        real.shape[-1] // 2
    )

    real = torch.roll(
        real,
        shifts=shifts,
        dims=(-2, -1)
    )

    imag = torch.roll(
        imag,
        shifts=shifts,
        dims=(-2, -1)
    )

    return real, imag


# =====================================================
# Inverse FFT Shift
# =====================================================

def ifftshift2d(real, imag):

    shifts = (
        -(real.shape[-2] // 2),
        -(real.shape[-1] // 2)
    )

    real = torch.roll(
        real,
        shifts=shifts,
        dims=(-2, -1)
    )

    imag = torch.roll(
        imag,
        shifts=shifts,
        dims=(-2, -1)
    )

    return real, imag
