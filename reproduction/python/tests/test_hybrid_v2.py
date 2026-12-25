
import pytest
import torch

from models import HybridMoireModelV2

from losses import HybridRestorationLoss


def test_parameter_count():

    model = HybridMoireModelV2()

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert total == 30937
    assert trainable == 25414


def test_output_shape():

    model = HybridMoireModelV2()

    x = torch.rand(2, 3, 32, 32)

    output = model(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()


def test_initial_identity():

    model = HybridMoireModelV2()

    x = torch.rand(1, 3, 32, 32)

    with torch.no_grad():

        restored, details = model(
            x,
            return_details=True
        )

    assert torch.equal(
        restored,
        details["fourier_restored"]
    )

    assert torch.count_nonzero(
        details["spatial_residual"]
    ).item() == 0


def test_gate_range():

    model = HybridMoireModelV2()

    x = torch.rand(1, 3, 32, 32)

    _, details = model(
        x,
        return_details=True
    )

    gate = details["gate"]

    assert gate.shape == x.shape

    assert gate.min().item() >= 0.0
    assert gate.max().item() <= 1.0


def test_correction_bound():

    model = HybridMoireModelV2(
        max_correction=0.1
    )

    with torch.no_grad():

        model.spatial_branch.residual_head.bias.fill_(
            100.0
        )

        model.spatial_branch.gate_head.bias.fill_(
            100.0
        )

    x = torch.rand(1, 3, 32, 32)

    _, details = model(
        x,
        return_details=True
    )

    correction = details["spatial_residual"]

    assert correction.abs().max().item() <= 0.100001


def test_removed_pattern():

    model = HybridMoireModelV2()

    x = torch.rand(1, 3, 32, 32)

    _, details = model(
        x,
        return_details=True
    )

    expected = (
        x - details["fourier_restored"]
    )

    assert torch.allclose(
        details["removed_pattern"],
        expected
    )


def test_hybrid_loss_value():

    criterion = HybridRestorationLoss(
        mse_weight=5.0,
        correction_weight=0.05
    )

    prediction = torch.tensor(
        [0.5, 0.3]
    )

    target = torch.tensor(
        [0.3, 0.3]
    )

    correction = torch.tensor(
        [0.02, 0.04]
    )

    loss, components = criterion(
        prediction,
        target,
        correction=correction
    )

    # L1 = 0.1
    # MSE = 0.02
    # Correction MAE = 0.03
    # Total = 0.1 + 5*0.02 + 0.05*0.03

    assert loss.item() == pytest.approx(
        0.2015,
        abs=1e-6
    )

    assert components["mse"].item() == pytest.approx(
        0.02,
        abs=1e-6
    )


def test_spatial_gradient():

    model = HybridMoireModelV2()

    criterion = HybridRestorationLoss()

    x = torch.rand(1, 3, 32, 32)

    target = torch.rand_like(x)

    prediction, details = model(
        x,
        return_details=True
    )

    loss, _ = criterion(
        prediction,
        target,
        correction=details["spatial_residual"]
    )

    loss.backward()

    assert all(
        p.grad is None
        for p in model.fourier_branch.parameters()
    )

    gradient = (
        model.spatial_branch.residual_head.weight.grad
    )

    assert gradient is not None

    assert torch.isfinite(gradient).all()

    assert gradient.abs().sum().item() > 0


def test_gate_gradient_after_first_step():

    model = HybridMoireModelV2()

    optimizer = torch.optim.Adam(
        model.spatial_branch.parameters(),
        lr=1e-4
    )

    x = torch.rand(1, 3, 32, 32)

    target = torch.zeros_like(x)

    for _ in range(2):

        optimizer.zero_grad()

        prediction = model(x)

        loss = (
            prediction - target
        ).square().mean()

        loss.backward()

        optimizer.step()

    gradient = (
        model.spatial_branch.gate_head.weight.grad
    )

    assert gradient is not None

    assert torch.isfinite(gradient).all()

    assert gradient.abs().sum().item() > 0


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS not available"
)
def test_mps_training():

    device = torch.device("mps")

    model = HybridMoireModelV2().to(device)

    criterion = HybridRestorationLoss()

    optimizer = torch.optim.Adam(
        model.spatial_branch.parameters(),
        lr=1e-4
    )

    x = torch.rand(
        2, 3, 64, 64,
        device=device
    )

    target = torch.rand_like(x)

    before = (
        model.spatial_branch.residual_head.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad()

    prediction, details = model(
        x,
        return_details=True
    )

    loss, _ = criterion(
        prediction,
        target,
        correction=details["spatial_residual"]
    )

    loss.backward()
    optimizer.step()

    torch.mps.synchronize()

    after = (
        model.spatial_branch.residual_head.weight
        .detach()
    )

    assert torch.isfinite(after).all()

    assert not torch.equal(
        before,
        after
    )
