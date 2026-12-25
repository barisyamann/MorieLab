import sys

import pytest
import torch
from torch.utils.data import DataLoader

from phase2_optimization import scale_correction, should_extend
from phase2_validation import source_bootstrap
from evaluate import spatial_correlation
from train import main
import train


def test_source_bootstrap_counts_sources_and_is_reproducible():
    constant = source_bootstrap([1, 1])
    assert constant["mean"] == constant["ci_2_5"] == constant["ci_97_5"] == 1
    assert constant["paired_sign_flip_p"] == 0.5
    assert constant["sources"] == 2
    assert source_bootstrap([-0.5, 0.3, 0.7]) == source_bootstrap([-0.5, 0.3, 0.7])


def test_gate_spatial_correlation_and_scaling():
    observed = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
    assert spatial_correlation(observed, -observed).item() == pytest.approx(-1)
    assert torch.isnan(spatial_correlation(observed, torch.zeros_like(observed))).all()
    assert torch.equal(scale_correction(observed, observed, 0), observed)
    assert torch.equal(scale_correction(observed, observed, 0.5), observed / 2)
    with pytest.raises(ValueError):
        scale_correction(observed, observed, 1.01)


def test_pilot_continuation_uses_psnr_and_degradation():
    control = {"psnr": 36.05, "degradation_pct": 3}
    assert should_extend({"psnr": 36.0, "degradation_pct": 8}, control)
    assert not should_extend({"psnr": 36.0, "degradation_pct": 8.5}, control)
    assert not should_extend({"psnr": 35.93, "degradation_pct": 3}, control)


def test_epoch_pause_and_resume_matches_continuous_run(tmp_path, monkeypatch):
    generator = torch.Generator().manual_seed(99)
    pairs = [
        {"corrupted": torch.rand(3, 16, 16, generator=generator),
         "clean": torch.rand(3, 16, 16, generator=generator)}
        for _ in range(4)
    ]

    class Augmented(torch.utils.data.Dataset):
        def __len__(self):
            return len(pairs)

        def __getitem__(self, index):
            item = pairs[index]
            # Consume CPU RNG independently from the shuffle generator.
            if torch.rand(()).item() > 0.5:
                return {key: value.flip(-1) for key, value in item.items()}
            return item

    def loaders(**kwargs):
        generator = torch.Generator().manual_seed(kwargs["seed"])
        return {
            "train": DataLoader(Augmented(), batch_size=2, shuffle=True, generator=generator),
            "validation": DataLoader(pairs, batch_size=2),
        }

    monkeypatch.setattr(train, "create_dataloaders", loaders)
    args = ["train.py", "--device", "cpu", "--model", "m1", "--epochs", "2", "--batch-size", "2"]
    monkeypatch.setattr(sys, "argv", args + ["--output-root", str(tmp_path / "continuous")])
    main()
    monkeypatch.setattr(sys, "argv", args + ["--output-root", str(tmp_path / "phased"), "--pause-after", "1"])
    main()
    state, = (tmp_path / "phased").rglob("resume.pt")
    monkeypatch.setattr(sys, "argv", args + ["--output-root", str(tmp_path / "phased"), "--resume-state", str(state)])
    main()
    continuous, = (tmp_path / "continuous").rglob("last.pt")
    actual = torch.load(state.with_name("last.pt"), weights_only=True)
    expected = torch.load(continuous, weights_only=True)
    assert actual["epoch"] == expected["epoch"] == 2
    assert actual["best_psnr"] == expected["best_psnr"]
    assert all(torch.equal(value, expected["model_state_dict"][key])
               for key, value in actual["model_state_dict"].items())


def test_fft_warmup_inference_cache_allows_backward():
    from transforms.custom_fft import _bit_reversal_indices, fft2d

    _bit_reversal_indices.cache_clear()
    with torch.inference_mode():
        fft2d(torch.ones(1, 1, 16, 16))
    x = torch.randn(1, 1, 16, 16, requires_grad=True)
    real, imaginary = fft2d(x, norm="ortho")
    (real.square().sum() + imaginary.square().sum()).backward()
    torch.testing.assert_close(x.grad, 2 * x, rtol=2e-5, atol=2e-5)


def test_quality_profile_screen_penalizes_validation_tradeoffs():
    import pandas as pd
    from phase2_finalization import quality_seed

    rows = [
        (42, 20, 36.15, .9459, 4.58, .00212),
        (123, 20, 36.16, .9456, .83, .00213),
        (2026, 20, 36.30, .9440, .40, .00213),
        (7, 5, 36.33, .9460, .20, .00210),
    ]
    trials = pd.DataFrame(rows, columns=["seed", "epoch_budget", "psnr", "ssim",
                                        "degradation_pct", "clean_mae"])
    assert quality_seed(trials).seed == 123
    assert quality_seed(trials[trials.seed != 123]).seed == 42


def test_profile_uses_archived_m2_config_when_history_has_no_lr():
    import pandas as pd
    from evaluate import BASELINES
    from phase2_finalization import freeze_profile

    runtime = pd.DataFrame([{
        "batch_size": 1, "device": "mps", "median_ms": 10.0, "mean_ms": 10.0,
        "p95_ms": 11.0, "throughput_images_per_s": 100.0, "parameters": 5523,
    }])
    profile = freeze_profile(
        BASELINES["M2 Final"], "M2",
        {"mean_psnr": 36.01, "ssim": .9437, "degradation_rate": 0},
        pd.Series({"mae": .002}), runtime, None,
    )
    assert profile["learning_rate"] > 0
    assert profile["best_epoch"] == 25
    assert len(profile["checkpoint_sha256"]) == 64
