
import pytest
import torch

from models import (
    HybridMoireModel,
    LearnableFourierFilter
)


def test_parameter_count():

    model = HybridMoireModel()

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert total == 63638
    assert trainable == 58115


def test_output_shape():

    model = HybridMoireModel()

    x = torch.rand(2, 3, 32, 32)

    restored = model(x)

    assert restored.shape == x.shape

    assert torch.isfinite(restored).all()


def test_initial_identity_refinement():

    model = HybridMoireModel()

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


def test_frozen_fourier():

    model = HybridMoireModel(
        freeze_fourier=True
    )

    assert all(
        not p.requires_grad
        for p in model.fourier_branch.parameters()
    )

    assert all(
        p.requires_grad
        for p in model.spatial_branch.parameters()
    )


def test_frozen_branch_eval_mode():

    model = HybridMoireModel(
        freeze_fourier=True
    )

    model.train()

    assert model.spatial_branch.training

    assert not model.fourier_branch.training


def test_unfreeze_fourier():

    model = HybridMoireModel()

    model.set_fourier_frozen(False)

    assert all(
        p.requires_grad
        for p in model.fourier_branch.parameters()
    )

    assert sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    ) == 63638


def test_spatial_gradient():

    model = HybridMoireModel()

    x = torch.rand(1, 3, 32, 32)

    target = torch.rand_like(x)

    prediction = model(x)

    loss = (
        prediction - target
    ).abs().mean()

    loss.backward()

    assert all(
        p.grad is None
        for p in model.fourier_branch.parameters()
    )

    gradient = (
        model.spatial_branch.output_conv.weight.grad
    )

    assert gradient is not None

    assert torch.isfinite(gradient).all()

    assert gradient.abs().sum().item() > 0


def test_checkpoint_loading(tmp_path):

    source = LearnableFourierFilter()

    checkpoint_path = tmp_path / "m2.pt"

    torch.save(
        {
            "model_name": "m2",
            "model_state_dict": source.state_dict()
        },
        checkpoint_path
    )

    model = HybridMoireModel()

    model.load_pretrained_fourier(
        checkpoint_path
    )

    for original, loaded in zip(
        source.parameters(),
        model.fourier_branch.parameters()
    ):

        assert torch.equal(
            original,
            loaded
        )

    x = torch.rand(1, 3, 32, 32)

    with torch.no_grad():

        expected = source(x)
        restored = model(x)

    assert torch.allclose(
        expected,
        restored,
        atol=1e-6
    )


def test_frozen_weights_unchanged():

    model = HybridMoireModel()

    optimizer = torch.optim.Adam(
        [
            p
            for p in model.parameters()
            if p.requires_grad
        ],
        lr=1e-3
    )

    before = [
        p.detach().clone()
        for p in model.fourier_branch.parameters()
    ]

    x = torch.rand(1, 3, 32, 32)
    target = torch.rand_like(x)

    optimizer.zero_grad()

    loss = (
        model(x) - target
    ).abs().mean()

    loss.backward()
    optimizer.step()

    for old, new in zip(
        before,
        model.fourier_branch.parameters()
    ):

        assert torch.equal(
            old,
            new.detach()
        )


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="MPS is not available"
)
def test_mps_training_step():

    device = torch.device("mps")

    model = HybridMoireModel().to(device)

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
        model.spatial_branch.output_conv.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad()

    prediction = model(x)

    loss = (
        prediction - target
    ).abs().mean()

    loss.backward()

    optimizer.step()

    torch.mps.synchronize()

    after = (
        model.spatial_branch.output_conv.weight
        .detach()
    )

    assert torch.isfinite(after).all()

    assert not torch.equal(
        before,
        after
    )
