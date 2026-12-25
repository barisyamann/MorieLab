import math

import pytest
import torch

from config import TrainingConfig
from dataset import validate_source_splits
from evaluate import BASELINES, INITIAL, load_model
from losses import HybridRestorationLoss
from models import HybridMoireModelV2
from train import build_criterion, build_optimizer, build_scheduler, build_teacher, forward_and_loss


@pytest.fixture
def target():
    return torch.zeros(2, 1, 1, 1, dtype=torch.float64)


def custom_loss(**kwargs):
    return HybridRestorationLoss(pixel_weight=0, mse_weight=0, correction_weight=0, **kwargs)


def test_log_mse_value_and_gradient(target):
    prediction = torch.tensor([.01, .3], dtype=target.dtype).reshape_as(target).requires_grad_()
    criterion = custom_loss(log_mse_weight=1)
    loss, _ = criterion(prediction, target)
    expected = (math.log(.01**2 + 1e-6) + math.log(.3**2 + 1e-6)) / 2
    assert loss.item() == pytest.approx(expected)
    assert torch.autograd.gradcheck(lambda value: criterion(value, target)[0], prediction)


def test_log_mse_at_zero(target):
    prediction = target.clone().requires_grad_()
    loss, _ = custom_loss(log_mse_weight=1)(prediction, target)
    loss.backward()
    assert loss.item() == pytest.approx(math.log(1e-6))
    assert torch.equal(prediction.grad, target)


@pytest.mark.parametrize("worse", [True, False])
def test_preservation_loss_and_isolation(target, worse):
    prediction = torch.full_like(target, .2, requires_grad=True)
    baseline = torch.full_like(target, .1 if worse else .3, requires_grad=True)
    loss, _ = custom_loss(preservation_weight=1)(prediction, target, baseline_prediction=baseline)
    loss.backward()
    expected = math.log((.2**2 + 1e-6) / (.1**2 + 1e-6)) if worse else 0
    assert loss.item() == pytest.approx(expected)
    assert baseline.grad is None
    assert torch.isfinite(prediction.grad).all()


def test_joint_groups_and_scheduler():
    config = TrainingConfig(model_name="m3_v2", fourier_lr=1e-5, spatial_lr=5e-5, plateau_scheduler=True)
    model = HybridMoireModelV2()
    assert [g["name"] for g in build_optimizer(config, model).param_groups] == ["spatial"]
    model.set_fourier_frozen(False)
    optimizer = build_optimizer(config, model)
    assert [g["lr"] for g in optimizer.param_groups] == [1e-5, 5e-5]
    scheduler = build_scheduler(config, optimizer)
    for _ in range(5):
        scheduler.step(36)
    assert [g["lr"] for g in optimizer.param_groups] == [5e-6, 2.5e-5]


@pytest.mark.parametrize("device_name", ["cpu", "mps"])
def test_joint_teacher_backward(device_name):
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    device = torch.device(device_name)
    config = TrainingConfig(model_name="m3_v2", freeze_fourier=False, preservation_weight=.05, log_mse_weight=.02)
    model = HybridMoireModelV2(freeze_fourier=False).to(device)
    teacher = build_teacher(config, device)
    x = torch.rand(2, 3, 32, 32, device=device)
    target = torch.rand_like(x)
    _, loss, _ = forward_and_loss(model, x, target, build_criterion(config), config, teacher)
    loss.backward()
    assert not teacher.training
    assert all(p.grad is None and not p.requires_grad for p in teacher.parameters())
    for branch in (model.fourier_branch, model.spatial_branch):
        assert all(torch.isfinite(p.grad).all() for p in branch.parameters() if p.grad is not None)
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in branch.parameters())


def test_old_checkpoint_selection_and_epoch_zero():
    device = torch.device("cpu")
    for label, expected in (("M1 Final", 16), ("M2 Final", 25), ("M3 V1 Last", 5),
                            ("M3 V2 Last", 5), ("M3 V2 Best Trained", 1)):
        _, epoch = load_model(BASELINES[label], device)
        assert epoch == expected
    with torch.no_grad():
        x = torch.rand(2, 3, 32, 32)
        m2, _ = load_model(BASELINES["M2 Final"], device)
        reference = m2(x)
        for path in INITIAL.values():
            model, epoch = load_model(path, device)
            assert epoch == 0
            assert torch.equal(model(x), reference)


def test_deterministic_initialization_and_split():
    torch.manual_seed(42)
    first = HybridMoireModelV2().state_dict()
    torch.manual_seed(42)
    second = HybridMoireModelV2().state_dict()
    assert all(torch.equal(first[key], second[key]) for key in first)
    assert validate_source_splits() == {
        "train": {"sources": 30, "pairs": 720},
        "validation": {"sources": 10, "pairs": 240},
        "test": {"sources": 10, "pairs": 240},
    }


def test_nonfinite_loss_is_observable(target):
    prediction = target.clone()
    prediction[0] = float("nan")
    loss, _ = custom_loss(log_mse_weight=1)(prediction, target)
    assert not torch.isfinite(loss)


@pytest.mark.parametrize("switch", ["residual_guidance", "adaptive_gate", "dilation", "learned_fusion"])
def test_architecture_ablation_keeps_initialization(switch):
    torch.manual_seed(42)
    normal = HybridMoireModelV2()
    torch.manual_seed(42)
    modified = HybridMoireModelV2(**{switch: False})
    assert normal.state_dict().keys() == modified.state_dict().keys()
    assert all(torch.equal(value, modified.state_dict()[key]) for key, value in normal.state_dict().items())
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(normal(x), modified(x))
    if switch == "dilation":
        assert all(conv.dilation == (1, 1) for block in modified.spatial_branch.multiscale_blocks for conv in block.branches)
    if switch == "adaptive_gate":
        _, details = modified(x, return_details=True)
        assert torch.allclose(details["gate"], torch.full_like(details["gate"], .26894142137))


def test_validation_uses_paired_psnr_reference():
    from metrics import batch_psnr
    from train import validate

    config = TrainingConfig(model_name="m3_v2")
    device = torch.device("cpu")
    model = HybridMoireModelV2()
    x = torch.rand(2, 3, 32, 32)
    clean = torch.rand_like(x)
    reference_scores = batch_psnr(model.fourier_branch(x), clean).tolist()
    image_ids = ["000001", "000002"]
    paired = []
    metrics = validate(
        model, [{"id": image_ids, "corrupted": x, "clean": clean}],
        build_criterion(config), device, config,
        validation_reference=dict(zip(image_ids, reference_scores)), per_image=paired,
    )
    assert metrics["m2_degradation_pct"] == 0
    assert metrics["mean_correction"] == 0
    assert paired == [{"id": image_id, "gain_over_m2": 0} for image_id in image_ids]


@pytest.mark.parametrize("device_name", ["cpu", "mps"])
def test_confidence_architecture_initialization_and_gradient(device_name):
    from models import HybridMoireModelV3
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    device = torch.device(device_name)
    torch.manual_seed(42)
    v2 = HybridMoireModelV2().to(device)
    random_after_v2 = torch.rand(3)
    torch.manual_seed(42)
    v3 = HybridMoireModelV3().to(device)
    assert torch.equal(torch.rand(3), random_after_v2)
    assert sum(p.numel() for p in v3.parameters()) == 30967
    x = torch.rand(2, 3, 32, 32, device=device)
    with torch.no_grad():
        assert torch.equal(v3(x), v2(x))
        output, details = v3(x, return_details=True)
        assert torch.equal(output, details["fourier_restored"])
        assert details["spectral_gate_bias"].abs().max().item() == 0
    # Once the residual head learns a correction, gradients reach confidence.
    with torch.no_grad():
        v3.spatial_branch.residual_head.bias.fill_(0.1)
    output, details = v3(x, return_details=True)
    output.mean().backward()
    gradient = v3.spatial_branch.confidence.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().max() > 0
    assert details["gate"].min() >= 0 and details["gate"].max() <= 1
    assert details["spatial_residual"].abs().max() <= v3.spatial_branch.max_correction
