"""Usage examples for MoireLab Dynamic Multi-Resolution Data Loader.

Demonstrates:
    1. Dynamic paired random-crop training at 256x256, 512x512, and 1024x1024.
    2. Full-resolution 1920x1080 deterministic validation / inference.
    3. Matched-region multi-context evaluation: measuring the EXACT SAME 256x256
       validation region under 256, 512, 1024, and 1920x1080 context windows.

Usage:
    python python/multires_usage_example.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "python"))

from multires_dataset import create_multires_dataloader, extract_roi  # noqa: E402


def main() -> None:
    print("=== 1. Training Dynamic Paired Random Crops ===")
    for crop_size, bs in ((256, 8), (512, 4), (1024, 2)):
        ds, loader = create_multires_dataloader(
            split="train",
            crop_size=crop_size,
            batch_size=bs,
            augment=True,
            crops_per_image=4,
            seed=42,
        )
        ds.set_epoch(0)
        batch = next(iter(loader))
        print(
            f"  train crop={crop_size}: len={len(ds)}, corrupted={tuple(batch['corrupted'].shape)}, "
            f"clean={tuple(batch['clean'].shape)}, first_id={batch['id'][0]}"
        )

    print("\n=== 2. Full-Resolution 1920x1080 Validation / Inference ===")
    val_ds, val_loader = create_multires_dataloader(
        split="validation", crop_size="full", batch_size=1, eval_mode="full"
    )
    batch = next(iter(val_loader))
    print(
        f"  val full-res: len={len(val_ds)}, corrupted={tuple(batch['corrupted'].shape)}, "
        f"clean={tuple(batch['clean'].shape)}, id={batch['id'][0]}"
    )

    print("\n=== 3. Matched-Region Multi-Context Evaluation (Same 256x256 ROI) ===")
    ref_roi = None
    for ctx in (256, 512, 1024, "full"):
        ds_ctx, _ = create_multires_dataloader(
            split="validation",
            crop_size=ctx,
            batch_size=1,
            eval_mode="matched_region",
            max_samples=5,
        )
        sample = ds_ctx[0]
        roi_clean = extract_roi(
            sample["clean"], sample["roi_x"], sample["roi_y"], sample["roi_w"], sample["roi_h"]
        )
        if ref_roi is None:
            ref_roi = roi_clean
        max_diff = float((roi_clean - ref_roi).abs().max().item())
        print(
            f"  context={str(ctx):>4s} -> tensor={tuple(sample['clean'].shape)}, "
            f"roi=({sample['roi_x']},{sample['roi_y']},{sample['roi_w']},{sample['roi_h']}), "
            f"ROI pixel diff vs 256={max_diff:.1e}"
        )


if __name__ == "__main__":
    main()
