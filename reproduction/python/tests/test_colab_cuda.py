"""Run explicitly in the Colab GPU runtime with its extracted archives."""
import os
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from colab_workflow import MODEL_FILES, PRETRAINED, verify_pretrained
from config import PROJECT_ROOT, TrainingConfig
from dataset import MoireDataset, create_dataloaders
from device import set_seed
from metrics import batch_mse, batch_psnr, batch_ssim
from train import build_criterion, build_model, build_teacher, forward_and_loss
from training_resume import load_resume
from transforms.custom_fft import fft2d, ifft2d

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime required")
CUDA = torch.device("cuda")


def test_cuda_fft_ifft_and_gradient():
    set_seed(42)
    x = torch.rand(2, 3, 32, 64, device=CUDA, requires_grad=True)
    real, imag = fft2d(x, norm="ortho")
    actual = torch.complex(real, imag)
    reference = torch.fft.fft2(x, norm="ortho")
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=2e-5)
    inverse, residual = ifft2d(real, imag, norm="ortho")
    torch.testing.assert_close(inverse, x, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(residual, torch.zeros_like(x), atol=2e-6, rtol=0)
    weights = torch.randn_like(reference)
    actual_grad, = torch.autograd.grad((actual * weights.conj()).real.sum(), x)
    expected_grad, = torch.autograd.grad((reference * weights.conj()).real.sum(), x)
    torch.testing.assert_close(actual_grad, expected_grad, atol=5e-6, rtol=5e-5)


@pytest.mark.parametrize("name", list(MODEL_FILES))
def test_cuda_pretrained_models_forward_backward(name):
    verify_pretrained()
    config = TrainingConfig(model_name=name, init_checkpoint=PRETRAINED / MODEL_FILES[name])
    model = build_model(config).to(CUDA).train()
    x = torch.rand(1, 3, 32, 32, device=CUDA)
    y = torch.rand_like(x)
    prediction, loss, _ = forward_and_loss(model, x, y, build_criterion(config), config)
    assert prediction.shape == x.shape and prediction.dtype == torch.float32
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max() > 0 for g in grads)
    if name == "m2":
        with torch.no_grad():
            output, details = model(x, return_details=True)
        mask = details["mask"]
        relative = (-torch.arange(mask.shape[-1], device=CUDA)) % mask.shape[-1]
        torch.testing.assert_close(mask, mask.index_select(-1, relative).index_select(-2, relative))
        torch.testing.assert_close(mask[..., 0, 0], torch.ones_like(mask[..., 0, 0]))
        torch.testing.assert_close(output.mean((-2, -1)), x.mean((-2, -1)), atol=2e-6, rtol=0)


def test_cuda_dataset_augmentation_and_metrics():
    root = Path(os.getenv("MOIRELAB_CUDA_DATASET", str(PROJECT_ROOT / "data/real_v1")))
    loaders = create_dataloaders(root=root, batch_size=2, augment=True, seed=42)
    batch = next(iter(loaders["train"]))
    x, y = (batch[key].to(CUDA) for key in ("corrupted", "clean"))
    assert x.shape == y.shape == (2, 3, 256, 256)
    assert x.dtype == y.dtype == torch.float32
    torch.testing.assert_close(batch_mse(x, y).cpu(), batch_mse(x.cpu(), y.cpu()), rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(batch_psnr(x, y).cpu(), batch_psnr(x.cpu(), y.cpu()), rtol=1e-5, atol=1e-5)
    assert (batch_ssim(x, y) == batch_ssim(x.cpu(), y.cpu())).all()
    row = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    a, b = MoireDataset._paired_augmentation(row, row + 10)
    torch.testing.assert_close(b - a, torch.full_like(a, 10))


def test_cuda_fixed_teacher_during_joint_training():
    config = TrainingConfig(
        model_name="m3_v2", init_checkpoint=PRETRAINED / MODEL_FILES["m3_v2"],
        teacher_checkpoint=PRETRAINED / MODEL_FILES["m2"], freeze_fourier=False,
        preservation_weight=.05, log_mse_weight=.02,
    )
    model = build_model(config).to(CUDA)
    teacher = build_teacher(config, CUDA)
    x = torch.rand(1, 3, 32, 32, device=CUDA)
    _, loss, _ = forward_and_loss(model, x, torch.rand_like(x), build_criterion(config), config, teacher)
    loss.backward()
    assert all(not p.requires_grad and p.grad is None for p in teacher.parameters())
    for branch in (model.fourier_branch, model.spatial_branch):
        grads = [p.grad for p in branch.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)


def test_cuda_epoch_resume_matches_continuous(tmp_path, monkeypatch):
    import train
    set_seed(42)
    samples = [{"corrupted": torch.rand(3, 16, 16), "clean": torch.rand(3, 16, 16)} for _ in range(2)]
    def loaders(**kwargs):
        return {
            "train": DataLoader(samples, batch_size=2, shuffle=True,
                                generator=torch.Generator().manual_seed(kwargs["seed"])),
            "validation": DataLoader(samples, batch_size=2),
        }
    monkeypatch.setattr(train, "create_dataloaders", loaders)
    args = ["train.py", "--device", "cuda", "--model", "m1", "--epochs", "2",
            "--batch-size", "2", "--plateau-scheduler"]
    def run(root, extra=()):
        monkeypatch.setattr(sys, "argv", [*args, "--output-root", str(root), *extra])
        train.main()
    run(tmp_path / "continuous")
    run(tmp_path / "paused", ("--pause-after", "1"))
    state, = (tmp_path / "paused").rglob("resume.pt")
    assert load_resume(state)["rng"]["device"].numel() > 0
    run(tmp_path / "paused", ("--resume-state", str(state)))
    reference, = (tmp_path / "continuous").rglob("resume.pt")
    target, actual = (load_resume(path) for path in (reference, state))
    assert actual["epoch"] == target["epoch"] == 2
    assert actual["scheduler"] == target["scheduler"]
    assert torch.equal(actual["rng"]["device"], target["rng"]["device"])
    for key, weights in target["checkpoints"]["last.pt"]["model_state_dict"].items():
        torch.testing.assert_close(actual["checkpoints"]["last.pt"]["model_state_dict"][key], weights)
