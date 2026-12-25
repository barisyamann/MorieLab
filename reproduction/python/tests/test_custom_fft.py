
import pytest
import torch

from transforms.custom_fft import (
    fft1d,
    ifft1d,
    fft2d,
    ifft2d,
    fftshift2d,
    ifftshift2d
)


def test_known_fft():

    x = torch.tensor(
        [4.0, 6.0, 2.0, 8.0]
    )

    real, imag = fft1d(
        x,
        norm="backward"
    )

    expected_real = torch.tensor(
        [20.0, 2.0, -8.0, 2.0]
    )

    expected_imag = torch.tensor(
        [0.0, 2.0, 0.0, -2.0]
    )

    assert torch.allclose(
        real, expected_real, atol=1e-5
    )

    assert torch.allclose(
        imag, expected_imag, atol=1e-5
    )


@pytest.mark.parametrize("n", [8, 64, 256])
def test_fft1d_accuracy(n):

    torch.manual_seed(42)

    x = torch.randn(
        3, n,
        dtype=torch.float64
    )

    real, imag = fft1d(x)

    reference = torch.fft.fft(
        x, norm="ortho"
    )

    assert torch.allclose(
        real, reference.real, atol=1e-10
    )

    assert torch.allclose(
        imag, reference.imag, atol=1e-10
    )


def test_fft2d_accuracy():

    x = torch.rand(
        2, 3, 32, 64,
        dtype=torch.float64
    )

    real, imag = fft2d(x)

    reference = torch.fft.fft2(
        x, norm="ortho"
    )

    assert torch.allclose(
        real, reference.real, atol=1e-10
    )

    assert torch.allclose(
        imag, reference.imag, atol=1e-10
    )


def test_fft_ifft_reconstruction():

    x = torch.rand(
        2, 3, 256, 256
    )

    real, imag = fft2d(x)

    restored_real, restored_imag = ifft2d(
        real, imag
    )

    assert torch.allclose(
        restored_real, x, atol=1e-5
    )

    assert restored_imag.abs().max() < 1e-5


def test_complex_input():

    real = torch.randn(
        4, 16,
        dtype=torch.float64
    )

    imag = torch.randn_like(real)

    output_real, output_imag = fft1d(
        real, imag
    )

    reference = torch.fft.fft(
        torch.complex(real, imag),
        norm="ortho"
    )

    assert torch.allclose(
        output_real,
        reference.real,
        atol=1e-10
    )

    assert torch.allclose(
        output_imag,
        reference.imag,
        atol=1e-10
    )


def test_backward_normalization():

    x = torch.rand(
        2, 16,
        dtype=torch.float64
    )

    real, imag = fft1d(
        x,
        norm="backward"
    )

    reference = torch.fft.fft(
        x,
        norm="backward"
    )

    assert torch.allclose(
        real, reference.real, atol=1e-10
    )

    restored_real, restored_imag = ifft1d(
        real,
        imag,
        norm="backward"
    )

    assert torch.allclose(
        restored_real, x, atol=1e-10
    )

    assert restored_imag.abs().max() < 1e-10


def test_fft_gradcheck():

    real = torch.rand(
        4, 4,
        dtype=torch.float64,
        requires_grad=True
    )

    imag = torch.rand(
        4, 4,
        dtype=torch.float64,
        requires_grad=True
    )

    assert torch.autograd.gradcheck(
        lambda r, i: fft2d(r, i),
        (real, imag),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3
    )


def test_gradient_matches_torch_fft():

    x_custom = torch.rand(
        1, 1, 8, 8,
        dtype=torch.float64,
        requires_grad=True
    )

    x_reference = (
        x_custom.detach()
        .clone()
        .requires_grad_(True)
    )

    weights_real = torch.randn_like(
        x_custom
    )

    weights_imag = torch.randn_like(
        x_custom
    )

    real, imag = fft2d(x_custom)

    custom_loss = (
        real * weights_real
        + imag * weights_imag
    ).sum()

    custom_loss.backward()

    reference = torch.fft.fft2(
        x_reference,
        norm="ortho"
    )

    reference_loss = (
        reference.real * weights_real
        + reference.imag * weights_imag
    ).sum()

    reference_loss.backward()

    assert torch.allclose(
        x_custom.grad,
        x_reference.grad,
        atol=1e-10,
        rtol=1e-8
    )


def test_invalid_fft_size():

    x = torch.rand(15)

    with pytest.raises(ValueError):

        fft1d(x)


def test_fftshift_inverse():

    x = torch.rand(
        2, 3, 16, 16
    )

    real, imag = fft2d(x)

    shifted_real, shifted_imag = fftshift2d(
        real, imag
    )

    reference = torch.fft.fftshift(
        torch.complex(real, imag),
        dim=(-2, -1)
    )

    assert torch.equal(
        shifted_real, reference.real
    )

    assert torch.equal(
        shifted_imag, reference.imag
    )

    original_real, original_imag = ifftshift2d(
        shifted_real,
        shifted_imag
    )

    assert torch.equal(
        original_real, real
    )

    assert torch.equal(
        original_imag, imag
    )


def test_parseval_theorem():

    x = torch.rand(
        1, 3, 32, 32,
        dtype=torch.float64
    )

    real, imag = fft2d(x)

    spatial_energy = x.square().sum()

    frequency_energy = (
        real.square() + imag.square()
    ).sum()

    assert torch.allclose(
        spatial_energy,
        frequency_energy,
        atol=1e-10,
        rtol=1e-10
    )


def test_learnable_mask_gradient():

    corrupted = torch.tensor(
        [4.0, 2.0],
        dtype=torch.float64
    )

    clean = torch.tensor(
        [3.0, 3.0],
        dtype=torch.float64
    )

    h = torch.tensor(
        0.8,
        dtype=torch.float64,
        requires_grad=True
    )

    real, imag = fft1d(
        corrupted,
        norm="backward"
    )

    mask = torch.stack([
        torch.ones_like(h),
        h
    ])

    restored_real, restored_imag = ifft1d(
        real * mask,
        imag * mask,
        norm="backward"
    )

    loss = (
        restored_real - clean
    ).square().mean()

    loss.backward()

    assert loss.item() == pytest.approx(
        0.64, abs=1e-10
    )

    assert h.grad.item() == pytest.approx(
        1.6, abs=1e-10
    )

    assert restored_imag.abs().max() < 1e-10

    with torch.no_grad():

        h -= 0.1 * h.grad

    assert h.item() == pytest.approx(
        0.64, abs=1e-10
    )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available"
)
def test_mps_forward_backward():

    device = torch.device("mps")

    x = torch.rand(
        2, 3, 32, 32,
        device=device,
        requires_grad=True
    )

    real, imag = fft2d(x)

    assert real.device.type == "mps"

    assert imag.device.type == "mps"

    reference = torch.fft.fft2(
        x.detach().cpu(),
        norm="ortho"
    )

    assert torch.allclose(
        real.detach().cpu(),
        reference.real,
        atol=1e-5,
        rtol=1e-4
    )

    assert torch.allclose(
        imag.detach().cpu(),
        reference.imag,
        atol=1e-5,
        rtol=1e-4
    )

    restored_real, restored_imag = ifft2d(
        real, imag
    )

    assert torch.allclose(
        restored_real, x, atol=1e-5
    )

    loss = restored_real.square().mean()

    loss.backward()

    expected_gradient = (
        2.0 * x.detach() / x.numel()
    )

    assert x.grad is not None

    assert torch.isfinite(x.grad).all()

    assert torch.allclose(
        x.grad,
        expected_gradient,
        atol=1e-6,
        rtol=1e-3
    )
