
import pytest
import torch

from src.hybrid.learnable_fourier import (
    LearnableFourierFilter,
    enforce_conjugate_symmetry,
    protect_dc
)

from src.hybrid.custom_fft import fft2d


def test_parameter_count():

    model = LearnableFourierFilter()

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 5523


def test_output_shape():

    model = LearnableFourierFilter()

    x = torch.rand(2, 3, 32, 32)

    output = model(x)

    assert output.shape == x.shape

    assert torch.isfinite(output).all()


def test_mask_range():

    model = LearnableFourierFilter()

    x = torch.rand(2, 3, 32, 32)

    _, details = model(
        x,
        return_details=True
    )

    mask = details["mask"]

    assert mask.shape == x.shape

    assert mask.min().item() >= 0.0

    assert mask.max().item() <= 1.0


def test_conjugate_symmetry():

    mask = torch.rand(1, 3, 16, 32)

    symmetric_mask = (
        enforce_conjugate_symmetry(mask)
    )

    rows = (
        -torch.arange(16)
    ) % 16

    cols = (
        -torch.arange(32)
    ) % 32

    counterpart = (
        symmetric_mask
        .index_select(-2, rows)
        .index_select(-1, cols)
    )

    assert torch.allclose(
        symmetric_mask,
        counterpart,
        atol=1e-7
    )


def test_dc_protection():

    mask = torch.rand(2, 3, 16, 16)

    protected = protect_dc(mask)

    assert torch.equal(
        protected[..., 0, 0],
        torch.ones(2, 3)
    )

    # All non-DC coefficients must remain unchanged.
    expected = mask.clone()

    expected[..., 0, 0] = 1.0

    assert torch.equal(
        expected,
        protected
    )


def test_identity_mask_reconstruction():

    x = torch.rand(1, 3, 32, 32)

    real, imag = fft2d(x)

    mask = torch.ones_like(real)

    restored_real, restored_imag = (
        LearnableFourierFilter.apply_mask(
            real,
            imag,
            mask
        )
    )

    assert torch.allclose(
        restored_real,
        x,
        atol=1e-5
    )

    assert restored_imag.abs().max() < 1e-5


def test_real_output():

    model = LearnableFourierFilter()

    x = torch.rand(1, 3, 64, 64)

    _, details = model(
        x,
        return_details=True
    )

    imaginary_output = details[
        "imaginary_output"
    ]

    assert imaginary_output.abs().max() < 1e-5


def test_near_identity_initialization():

    torch.manual_seed(42)

    model = LearnableFourierFilter()

    x = torch.rand(1, 3, 64, 64)

    with torch.no_grad():

        restored = model(x)

    error = (
        restored - x
    ).abs().mean()

    assert error.item() < 0.005

    # DC protection preserves channel means.
    assert torch.allclose(
        restored.mean(dim=(-2, -1)),
        x.mean(dim=(-2, -1)),
        atol=1e-6
    )


def test_gradient_flow():

    torch.manual_seed(42)

    model = LearnableFourierFilter()

    x = torch.rand(1, 3, 32, 32)

    target = torch.rand_like(x)

    prediction = model(x)

    loss = (
        prediction - target
    ).abs().mean()

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    output_gradient = (
        model.frequency_cnn.output_conv.weight.grad
    )

    assert output_gradient.abs().sum().item() > 0


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available"
)
def test_mps_training_step():

    device = torch.device("mps")

    model = LearnableFourierFilter().to(
        device
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    x = torch.rand(
        1, 3, 64, 64,
        device=device
    )

    target = torch.rand_like(x)

    before = (
        model.frequency_cnn.output_conv.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    prediction = model(x)

    loss = (
        prediction - target
    ).abs().mean()

    loss.backward()

    optimizer.step()

    torch.mps.synchronize()

    after = (
        model.frequency_cnn.output_conv.weight
        .detach()
    )

    assert torch.isfinite(after).all()

    assert not torch.equal(
        before,
        after
    )
