
import pytest
import torch
import numpy as np

from config import TrainingConfig
from device import get_device, set_seed
from losses import RestorationLoss
from metrics import (
    batch_mse,
    batch_psnr,
    batch_ssim
)
from models import ResidualCNN


def test_config():

    config = TrainingConfig()

    assert config.batch_size == 4
    assert config.features == 32
    assert config.num_blocks == 4


def test_cpu_device():

    device = get_device("cpu")

    assert device.type == "cpu"


def test_seed_reproducibility():

    set_seed(42)
    a = torch.rand(10)

    set_seed(42)
    b = torch.rand(10)

    assert torch.equal(a, b)


def test_pixel_loss():

    prediction = torch.tensor(
        [0.2, 0.5, 0.8]
    )

    target = torch.tensor(
        [0.1, 0.5, 0.9]
    )

    criterion = RestorationLoss()

    loss, _ = criterion(
        prediction, target
    )

    assert loss.item() == pytest.approx(
        0.2 / 3,
        abs=1e-6
    )


def test_identity_loss():

    target = torch.rand(
        1, 3, 16, 16
    )

    criterion = RestorationLoss(
        pixel_weight=1.0,
        identity_weight=0.1
    )

    loss, _ = criterion(
        target,
        target,
        identity_prediction=target
    )

    assert loss.item() == 0.0


def test_frequency_loss():

    target = torch.rand(
        1, 3, 16, 16
    )

    prediction = target.clone()
    prediction.requires_grad_(True)

    criterion = RestorationLoss(
        pixel_weight=1.0,
        frequency_weight=0.1
    )

    loss, _ = criterion(
        prediction,
        target
    )

    assert loss.item() == pytest.approx(
        0.0,
        abs=1e-7
    )

    loss.backward()

    assert prediction.grad is not None

    assert torch.isfinite(
        prediction.grad
    ).all()


def test_frequency_gradient():

    prediction = torch.rand(
        1, 3, 16, 16,
        requires_grad=True
    )

    target = torch.rand_like(
        prediction
    )

    criterion = RestorationLoss(
        pixel_weight=0.0,
        frequency_weight=1.0
    )

    loss, _ = criterion(
        prediction,
        target
    )

    loss.backward()

    assert prediction.grad is not None

    assert torch.isfinite(
        prediction.grad
    ).all()

    assert torch.count_nonzero(
        prediction.grad
    ).item() > 0


def test_mse():

    prediction = torch.full(
        (2, 3, 16, 16),
        0.1
    )

    target = torch.zeros_like(
        prediction
    )

    mse = batch_mse(
        prediction,
        target
    )

    assert torch.allclose(
        mse,
        torch.tensor([0.01, 0.01]),
        atol=1e-6
    )


def test_psnr():

    prediction = torch.full(
        (2, 3, 16, 16),
        0.1
    )

    target = torch.zeros_like(
        prediction
    )

    psnr = batch_psnr(
        prediction,
        target
    )

    assert torch.allclose(
        psnr,
        torch.tensor([20.0, 20.0]),
        atol=1e-4
    )


def test_ssim_identity():

    target = torch.rand(
        2, 3, 32, 32
    )

    scores = batch_ssim(
        target,
        target
    )

    assert np.allclose(
        scores,
        np.ones(2),
        atol=1e-6
    )


def test_training_step():

    set_seed(42)

    model = ResidualCNN()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    criterion = RestorationLoss()

    corrupted = torch.rand(
        2, 3, 32, 32
    )

    clean = corrupted * 0.9

    before = (
        model.output_conv.weight
        .detach()
        .clone()
    )

    optimizer.zero_grad()

    prediction = model(corrupted)

    loss, _ = criterion(
        prediction,
        clean
    )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    after = (
        model.output_conv.weight
        .detach()
    )

    assert not torch.equal(
        before,
        after
    )

    assert torch.isfinite(after).all()
