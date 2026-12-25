
import torch

from models.residual_cnn import (
    ResidualCNN,
    ResidualBlock
)


def test_residual_block_shape():

    block = ResidualBlock(channels=32)

    x = torch.rand(2, 32, 32, 32)

    y = block(x)

    assert y.shape == x.shape


def test_model_output_shape():

    model = ResidualCNN()

    x = torch.rand(2, 3, 64, 64)

    y = model(x)

    assert y.shape == x.shape


def test_parameter_count():

    model = ResidualCNN()

    count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert count == 75747


def test_residual_prediction():

    model = ResidualCNN()

    x = torch.rand(1, 3, 32, 32)

    residual = model.predict_residual(x)

    restored = model(x)

    assert torch.allclose(
        restored,
        x - residual
    )


def test_gradient_flow():

    model = ResidualCNN()

    x = torch.rand(1, 3, 32, 32)
    target = torch.rand_like(x)

    prediction = model(x)

    loss = torch.mean(
        torch.abs(prediction - target)
    )

    loss.backward()

    for parameter in model.parameters():

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

    assert any(
        torch.count_nonzero(p.grad).item() > 0
        for p in model.parameters()
    )


def test_finite_output():

    model = ResidualCNN()

    x = torch.rand(1, 3, 64, 64)

    with torch.no_grad():

        y = model(x)

    assert torch.isfinite(y).all()


def test_identity_initialization():

    torch.manual_seed(42)

    model = ResidualCNN()

    x = torch.rand(1, 3, 32, 32)

    with torch.no_grad():

        y = model(x)

    error = torch.mean(
        torch.abs(y - x)
    ).item()

    assert error < 0.05
