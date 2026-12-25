"""Unit tests for full-resolution FHDMi dataset (data/real_full) and MultiResMoireDataset."""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "python"))

from dataset import MoireDataset, validate_source_splits  # noqa: E402
from multires_dataset import (  # noqa: E402
    DEFAULT_FULLRES_ROOT,
    MultiResMoireDataset,
    compute_clamped_context_box,
    create_multires_dataloader,
    extract_roi,
    paired_geometric_augment,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def test_fullres_manifest_integrity_and_train_val_isolation() -> None:
    full_manifest = pd.read_csv(
        DEFAULT_FULLRES_ROOT / "full_manifest.csv",
        dtype={"PairID": str, "SourceID": str, "SceneID": str, "Split": str},
        keep_default_na=False,
    )
    assert len(full_manifest) == 310
    assert (full_manifest["Split"] == "train").sum() == 249
    assert (full_manifest["Split"] == "validation").sum() == 61
    assert (full_manifest["Width"] == 1920).all()
    assert (full_manifest["Height"] == 1080).all()

    tr = full_manifest[full_manifest["Split"] == "train"]
    va = full_manifest[full_manifest["Split"] == "validation"]
    assert len(set(tr["PairID"]) & set(va["PairID"])) == 0
    assert len(set(tr["SourceID"]) & set(va["SourceID"])) == 0
    assert len(set(tr["SceneID"]) & set(va["SceneID"])) == 0
    assert len(set(tr["SourceSHA256"]) & set(va["SourceSHA256"])) == 0
    assert len(set(tr["TargetSHA256"]) & set(va["TargetSHA256"])) == 0

    # Spot-check SHA-256 on disk for first train & validation pair
    for row in (tr.iloc[0], va.iloc[0]):
        assert _sha256(DEFAULT_FULLRES_ROOT / row["Corrupted_Path"]) == row["SourceSHA256"]
        assert _sha256(DEFAULT_FULLRES_ROOT / row["Clean_Path"]) == row["TargetSHA256"]

    # Validate patch_grid_mapping covers all 8,680 real_v1 patches
    pmap = pd.read_csv(DEFAULT_FULLRES_ROOT / "patch_grid_mapping.csv")
    assert len(pmap) == 8680
    assert (pmap["Split"] == "train").sum() == 6972
    assert (pmap["Split"] == "validation").sum() == 1708


@pytest.mark.parametrize(
    "crop_size,expected_hw",
    [
        (256, (256, 256)),
        (512, (512, 512)),
        (1024, (1024, 1024)),
        ("full", (1080, 1920)),
        (None, (1080, 1920)),
    ],
)
def test_all_supported_resolutions_tensor_shapes(crop_size, expected_hw) -> None:
    ds_tr = MultiResMoireDataset(
        root=DEFAULT_FULLRES_ROOT, split="train", crop_size=crop_size, augment=True, seed=42, max_samples=2
    )
    sample_tr = ds_tr[0]
    assert sample_tr["corrupted"].shape == (3, *expected_hw)
    assert sample_tr["clean"].shape == (3, *expected_hw)
    assert sample_tr["corrupted"].dtype == torch.float32
    assert 0.0 <= float(sample_tr["corrupted"].min()) <= float(sample_tr["corrupted"].max()) <= 1.0

    ds_va = MultiResMoireDataset(
        root=DEFAULT_FULLRES_ROOT, split="validation", crop_size=crop_size, augment=False, seed=42, max_samples=2
    )
    sample_va = ds_va[0]
    assert sample_va["corrupted"].shape == (3, *expected_hw)
    assert sample_va["clean"].shape == (3, *expected_hw)


def test_paired_crop_coordinate_accuracy_against_full_image() -> None:
    ds_full = MultiResMoireDataset(
        root=DEFAULT_FULLRES_ROOT, split="train", crop_size="full", augment=False, seed=42, max_samples=3
    )
    ds_crop = MultiResMoireDataset(
        root=DEFAULT_FULLRES_ROOT, split="train", crop_size=512, augment=False, seed=42, max_samples=3
    )
    full_s = ds_full[0]
    crop_s = ds_crop[0]
    x, y, w, h = crop_s["crop_x"], crop_s["crop_y"], crop_s["crop_w"], crop_s["crop_h"]
    assert (w, h) == (512, 512)
    assert 0 <= x <= 1920 - 512 and 0 <= y <= 1080 - 512
    torch.testing.assert_close(crop_s["corrupted"], full_s["corrupted"][:, y : y + h, x : x + w])
    torch.testing.assert_close(crop_s["clean"], full_s["clean"][:, y : y + h, x : x + w])


def test_augmentation_paired_consistency_and_val_forbidden() -> None:
    with pytest.raises(ValueError):
        MultiResMoireDataset(root=DEFAULT_FULLRES_ROOT, split="validation", crop_size=256, augment=True)

    # Identical tensors must remain bit-identical after paired geometric augmentation
    x = torch.arange(3 * 16 * 16, dtype=torch.float32).reshape(3, 16, 16)
    y = x.clone()
    rng = random.Random(123)
    for _ in range(10):
        xa, ya, _ = paired_geometric_augment(x, y, rng)
        torch.testing.assert_close(xa, ya)
        assert xa.shape == (3, 16, 16)

    # Rectangular full-res tensor must preserve (3, 10, 20) shape under augmentation
    xr = torch.arange(3 * 10 * 20, dtype=torch.float32).reshape(3, 10, 20)
    for _ in range(10):
        xra, yra, info = paired_geometric_augment(xr, xr.clone(), rng)
        assert xra.shape == (3, 10, 20)
        assert info["rot_k"] in (0, 2)
        torch.testing.assert_close(xra, yra)


def test_deterministic_validation_and_matched_region_multi_context() -> None:
    # Center validation must be bit-identical across repeated calls
    ds1 = MultiResMoireDataset(root=DEFAULT_FULLRES_ROOT, split="validation", crop_size=512, eval_mode="center", max_samples=2)
    ds2 = MultiResMoireDataset(root=DEFAULT_FULLRES_ROOT, split="validation", crop_size=512, eval_mode="center", max_samples=2)
    torch.testing.assert_close(ds1[0]["corrupted"], ds2[0]["corrupted"])
    torch.testing.assert_close(ds1[0]["clean"], ds2[0]["clean"])

    # Matched-region multi-context: extracting ROI from 256, 512, 1024, and 1920x1080
    # must yield bit-identical 256x256 pixels for both corrupted and clean!
    ref_corr, ref_clean = None, None
    for ctx in (256, 512, 1024, "full"):
        ds_ctx = MultiResMoireDataset(
            root=DEFAULT_FULLRES_ROOT, split="validation", crop_size=ctx, eval_mode="matched_region", max_samples=3
        )
        s = ds_ctx[0]
        roi_c = extract_roi(s["corrupted"], s["roi_x"], s["roi_y"], s["roi_w"], s["roi_h"])
        roi_t = extract_roi(s["clean"], s["roi_x"], s["roi_y"], s["roi_w"], s["roi_h"])
        assert roi_c.shape == (3, 256, 256) and roi_t.shape == (3, 256, 256)
        if ref_corr is None:
            ref_corr, ref_clean = roi_c, roi_t
        else:
            torch.testing.assert_close(roi_c, ref_corr)
            torch.testing.assert_close(roi_t, ref_clean)

    # Edge-case clamping near bottom-right corner
    cx, cy, rx, ry, rw, rh = compute_clamped_context_box(1536, 768, 256, 256, 1024, 1024, 1920, 1080)
    assert 0 <= cx <= 1920 - 1024 and 0 <= cy <= 1080 - 1024
    assert cx + rx == 1536 and cy + ry == 768 and (rw, rh) == (256, 256)


def test_reproducible_training_epochs_and_backward_compatibility() -> None:
    ds_a, loader_a = create_multires_dataloader(
        root=DEFAULT_FULLRES_ROOT, split="train", crop_size=256, batch_size=2,
        augment=True, crops_per_image=2, seed=77, max_samples=4
    )
    ds_b, loader_b = create_multires_dataloader(
        root=DEFAULT_FULLRES_ROOT, split="train", crop_size=256, batch_size=2,
        augment=True, crops_per_image=2, seed=77, max_samples=4
    )
    ds_a.set_epoch(1)
    ds_b.set_epoch(1)
    ba = next(iter(loader_a))
    bb = next(iter(loader_b))
    torch.testing.assert_close(ba["corrupted"], bb["corrupted"])
    torch.testing.assert_close(ba["clean"], bb["clean"])

    # Backward compatibility: existing MoireDataset still works cleanly on data/real_v1
    real_v1 = PROJECT_ROOT / "data" / "real_v1"
    if real_v1.exists():
        split_summary = validate_source_splits(real_v1)
        assert split_summary["train"]["pairs"] == 6972
        assert split_summary["validation"]["pairs"] == 1708
        old_ds = MoireDataset(root=real_v1, split="validation", augment=False, image_size=256)
        old_item = old_ds[0]
        assert old_item["corrupted"].shape == (3, 256, 256)
