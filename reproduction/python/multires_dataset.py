"""Dynamic Multi-Resolution Data Loader for MoireLab full-resolution FHDMi images.

Supports runtime paired cropping without pre-duplicating images on disk:
    - 256x256
    - 512x512
    - 1024x1024
    - Original 1920x1080 (``crop_size="full"`` or ``crop_size=None``)

Features:
    - Dynamic paired random crops with identical ``(crop_x, crop_y, crop_w, crop_h)``
      for ``corrupted`` and ``clean`` during training.
    - Simultaneous geometric augmentation (hflip, vflip, 90-degree rotations for
      square crops; 0/180-degree rotations for rectangular crops) strictly on ``train``.
    - Deterministic validation supporting:
      * ``eval_mode="center"``: deterministic center crop per validation image.
      * ``eval_mode="full"``: full-resolution 1920x1080 inference.
      * ``eval_mode="matched_region"``: evaluates the EXACT SAME 256x256 ``real_v1``
        target region under any surrounding context size (256, 512, 1024, or 1920x1080),
        returning relative ROI coordinates ``(roi_x, roi_y, roi_w, roi_h)`` and
        ``extract_roi()`` helper.
    - Reproducible seeding (``seed``, ``set_epoch(epoch)``, ``worker_init_fn``).
    - Low RAM / disk footprint: Pillow crops BEFORE float32 tensor conversion.
    - Leaves existing ``python/dataset.py`` (``MoireDataset``) 100% untouched.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULLRES_ROOT = PROJECT_ROOT / "data" / "real_full"
VALID_SPLITS = ("train", "validation")
SUPPORTED_PRESETS = (256, 512, 1024, "full", None)


def resolve_crop_hw(
    crop_size: int | str | tuple[int, int] | None,
    img_height: int,
    img_width: int,
) -> tuple[int, int]:
    """Normalize ``crop_size`` into a validated ``(crop_h, crop_w)`` tuple."""
    if crop_size is None or (isinstance(crop_size, str) and crop_size.lower() == "full"):
        return int(img_height), int(img_width)
    if isinstance(crop_size, (int, np.integer)) and not isinstance(crop_size, bool):
        s = int(crop_size)
        crop_h, crop_w = s, s
    elif isinstance(crop_size, (tuple, list)) and len(crop_size) == 2:
        crop_h, crop_w = int(crop_size[0]), int(crop_size[1])
    else:
        raise ValueError(
            f"crop_size must be int, (H, W) tuple, 'full', or None; got {crop_size!r}."
        )
    if crop_h < 1 or crop_w < 1:
        raise ValueError(f"Crop dimensions must be >= 1, got ({crop_h}, {crop_w}).")
    if crop_h > img_height or crop_w > img_width:
        raise ValueError(
            f"Crop ({crop_h}x{crop_w}) exceeds image dimensions ({img_height}x{img_width})."
        )
    return crop_h, crop_w


def compute_clamped_context_box(
    eval_x: int,
    eval_y: int,
    eval_w: int,
    eval_h: int,
    ctx_w: int,
    ctx_h: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int, int, int]:
    """Center a ``(ctx_w, ctx_h)`` context window around ``(eval_x, eval_y, eval_w, eval_h)``.

    Clamps strictly inside ``[0, img_w] x [0, img_h]`` while guaranteeing the evaluation
    region is completely contained inside the context window.

    Returns:
        ``(ctx_x, ctx_y, roi_x, roi_y, eval_w, eval_h)`` where ``roi_x = eval_x - ctx_x``
        and ``roi_y = eval_y - ctx_y`` locate the exact evaluation region inside the crop.
    """
    if ctx_w < eval_w or ctx_h < eval_h:
        raise ValueError(
            f"Context ({ctx_w}x{ctx_h}) must be >= eval region ({eval_w}x{eval_h})."
        )
    if ctx_w > img_w or ctx_h > img_h:
        raise ValueError(
            f"Context ({ctx_w}x{ctx_h}) exceeds image ({img_w}x{img_h})."
        )

    center_x = eval_x + eval_w // 2
    center_y = eval_y + eval_h // 2
    ctx_x = max(0, min(img_w - ctx_w, center_x - ctx_w // 2))
    ctx_y = max(0, min(img_h - ctx_h, center_y - ctx_h // 2))

    # Guarantee full containment of [eval_x, eval_x + eval_w] and [eval_y, eval_y + eval_h]
    ctx_x = min(ctx_x, eval_x)
    ctx_x = max(ctx_x, eval_x + eval_w - ctx_w)
    ctx_y = min(ctx_y, eval_y)
    ctx_y = max(ctx_y, eval_y + eval_h - ctx_h)

    roi_x = eval_x - ctx_x
    roi_y = eval_y - ctx_y
    return int(ctx_x), int(ctx_y), int(roi_x), int(roi_y), int(eval_w), int(eval_h)


def extract_roi(
    tensor: torch.Tensor,
    roi_x: int,
    roi_y: int,
    roi_w: int,
    roi_h: int,
) -> torch.Tensor:
    """Slice the matched evaluation ROI from a ``(C, H, W)`` or ``(B, C, H, W)`` tensor."""
    return tensor[..., roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]


def paired_geometric_augment(
    corrupted: torch.Tensor,
    clean: torch.Tensor,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | bool]]:
    """Apply identical random flips and rotations to ``(corrupted, clean)`` tensors.

    Uses 0/90/180/270 rotations for square crops (``H == W``) and 0/180 rotations for
    rectangular images (e.g. ``1080x1920``) to preserve consistent tensor shapes in batches.
    """
    hflip = rng.random() < 0.5
    vflip = rng.random() < 0.5
    is_square = corrupted.shape[-2] == corrupted.shape[-1]
    rot_k = rng.randrange(0, 4) if is_square else (2 if rng.random() < 0.5 else 0)

    if hflip:
        corrupted = torch.flip(corrupted, dims=[2])
        clean = torch.flip(clean, dims=[2])
    if vflip:
        corrupted = torch.flip(corrupted, dims=[1])
        clean = torch.flip(clean, dims=[1])
    if rot_k > 0:
        corrupted = torch.rot90(corrupted, k=rot_k, dims=[1, 2])
        clean = torch.rot90(clean, k=rot_k, dims=[1, 2])

    return (
        corrupted.contiguous(),
        clean.contiguous(),
        {"hflip": hflip, "vflip": vflip, "rot_k": rot_k},
    )


class MultiResMoireDataset(Dataset):
    """Dynamic multi-resolution paired dataset over ``data/real_full/``.

    Args:
        root: Path to ``data/real_full``.
        split: ``"train"`` or ``"validation"``.
        crop_size: ``256``, ``512``, ``1024``, ``"full"`` / ``None`` (1920x1080),
            or explicit ``(H, W)`` tuple.
        augment: Enable simultaneous geometric augmentation (``train`` split ONLY).
        crops_per_image: Virtual multiplier per epoch for training random crops (default 1).
        eval_mode: Validation cropping mode:
            - ``"center"``: deterministic center crop per validation image.
            - ``"full"``: full-resolution 1920x1080 per validation image.
            - ``"matched_region"``: iterates over ``patch_grid_mapping.csv`` regions for
              the split, centering a ``crop_size`` context window on each 256x256 region
              and returning exact relative ROI coordinates ``(roi_x, roi_y, roi_w, roi_h)``.
        seed: Base random seed for reproducible cropping & augmentation.
        max_samples: Optional cap on number of regions/images (useful for quick diagnostics).
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_FULLRES_ROOT,
        split: str = "train",
        crop_size: int | str | tuple[int, int] | None = 256,
        augment: bool = False,
        crops_per_image: int = 1,
        eval_mode: str = "center",
        seed: int = 42,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}. Expected one of {VALID_SPLITS}.")
        if augment and split != "train":
            raise ValueError("Augmentation is allowed only for split='train'.")
        if crops_per_image < 1:
            raise ValueError(f"crops_per_image must be >= 1, got {crops_per_image}.")
        if eval_mode not in ("center", "full", "matched_region"):
            raise ValueError(f"Invalid eval_mode: {eval_mode!r}.")

        self.root = Path(root)
        self.split = split
        self.crop_size = "full" if (split == "validation" and eval_mode == "full") else crop_size
        self.augment = bool(augment)
        self.crops_per_image = int(crops_per_image) if split == "train" else 1
        self.eval_mode = eval_mode
        self.seed = int(seed)
        self.epoch = 0

        meta_path = self.root / split / "metadata.csv"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing metadata.csv: {meta_path}")
        self.metadata = pd.read_csv(
            meta_path,
            dtype={"ID": str, "PairID": str, "SourceID": str, "SceneID": str, "Split": str},
            keep_default_na=False,
        )
        if not (self.metadata["Split"] == split).all():
            raise ValueError(f"Split column mismatch in {meta_path}")

        self.regions: pd.DataFrame | None = None
        if split == "validation" and eval_mode == "matched_region":
            map_path = self.root / "patch_grid_mapping.csv"
            if not map_path.is_file():
                raise FileNotFoundError(f"Missing patch_grid_mapping.csv: {map_path}")
            pmap = pd.read_csv(
                map_path,
                dtype={"Patch_ID": str, "PairID": str, "SourceID": str, "SceneID": str, "Split": str},
                keep_default_na=False,
            )
            pmap = pmap[pmap["Split"] == split].reset_index(drop=True)
            if max_samples is not None:
                pmap = pmap.iloc[: int(max_samples)].reset_index(drop=True)
            self.regions = pmap
        elif max_samples is not None:
            self.metadata = self.metadata.iloc[: int(max_samples)].reset_index(drop=True)

        # Validate crop_size against first image dimensions immediately
        first_h = int(self.metadata.iloc[0]["Height"])
        first_w = int(self.metadata.iloc[0]["Width"])
        self.crop_h, self.crop_w = resolve_crop_hw(self.crop_size, first_h, first_w)

    def set_epoch(self, epoch: int) -> None:
        """Set epoch index for deterministic epoch-varying random crops during training."""
        self.epoch = int(epoch)

    def _item_rng(self, index: int) -> random.Random:
        """Deterministic per-(seed, epoch, index) RNG so multi-worker loading is reproducible."""
        mixed = (self.seed * 1_000_003 + self.epoch * 97_531 + index * 31_337) & 0xFFFFFFFF
        return random.Random(mixed)

    @staticmethod
    def _load_cropped_tensor(path: Path, x: int, y: int, w: int, h: int) -> torch.Tensor:
        """Open PNG, crop BEFORE tensor conversion to minimize RAM, and return float32 [0,1]."""
        with Image.open(path) as img:
            img = img.convert("RGB")
            if (x, y, w, h) != (0, 0, img.size[0], img.size[1]):
                img = img.crop((x, y, x + w, y + h))
            return to_tensor(img)

    def __len__(self) -> int:
        if self.regions is not None:
            return len(self.regions)
        return len(self.metadata) * self.crops_per_image

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.regions is not None:
            # Deterministic matched-region multi-context evaluation
            r = self.regions.iloc[index]
            img_w, img_h = int(r["Full_Width"]), int(r["Full_Height"])
            ctx_h, ctx_w = resolve_crop_hw(self.crop_size, img_h, img_w)
            eval_x, eval_y = int(r["Patch_X"]), int(r["Patch_Y"])
            eval_w, eval_h = int(r["Patch_Width"]), int(r["Patch_Height"])
            crop_x, crop_y, roi_x, roi_y, roi_w, roi_h = compute_clamped_context_box(
                eval_x, eval_y, eval_w, eval_h, ctx_w, ctx_h, img_w, img_h
            )
            corrupted_path = self.root / str(r["Corrupted_Path"])
            clean_path = self.root / str(r["Clean_Path"])
            corrupted = self._load_cropped_tensor(corrupted_path, crop_x, crop_y, ctx_w, ctx_h)
            clean = self._load_cropped_tensor(clean_path, crop_x, crop_y, ctx_w, ctx_h)
            return {
                "corrupted": corrupted,
                "clean": clean,
                "id": str(r["Patch_ID"]),
                "pair_id": str(r["PairID"]),
                "source_id": str(r["SourceID"]),
                "scene_id": str(r["SceneID"]),
                "model": "real",
                "severity": "unknown",
                "split": self.split,
                "crop_x": crop_x,
                "crop_y": crop_y,
                "crop_w": ctx_w,
                "crop_h": ctx_h,
                "roi_x": roi_x,
                "roi_y": roi_y,
                "roi_w": roi_w,
                "roi_h": roi_h,
            }

        img_idx = index % len(self.metadata)
        row = self.metadata.iloc[img_idx]
        img_h, img_w = int(row["Height"]), int(row["Width"])
        crop_h, crop_w = resolve_crop_hw(self.crop_size, img_h, img_w)

        if self.split == "train":
            rng = self._item_rng(index)
            crop_x = rng.randint(0, img_w - crop_w) if img_w > crop_w else 0
            crop_y = rng.randint(0, img_h - crop_h) if img_h > crop_h else 0
        else:
            # Deterministic center crop (or full 0,0 for 1920x1080)
            crop_x = (img_w - crop_w) // 2
            crop_y = (img_h - crop_h) // 2
            rng = None

        corrupted_path = self.root / str(row["Corrupted_Path"])
        clean_path = self.root / str(row["Clean_Path"])
        corrupted = self._load_cropped_tensor(corrupted_path, crop_x, crop_y, crop_w, crop_h)
        clean = self._load_cropped_tensor(clean_path, crop_x, crop_y, crop_w, crop_h)

        if self.augment and rng is not None:
            corrupted, clean, _ = paired_geometric_augment(corrupted, clean, rng)

        return {
            "corrupted": corrupted,
            "clean": clean,
            "id": str(row["ID"]),
            "pair_id": str(row["PairID"]),
            "source_id": str(row["SourceID"]),
            "scene_id": str(row["SceneID"]),
            "model": str(row["Model"]),
            "severity": str(row["Severity"]),
            "split": self.split,
            "crop_x": int(crop_x),
            "crop_y": int(crop_y),
            "crop_w": int(crop_w),
            "crop_h": int(crop_h),
            "roi_x": 0,
            "roi_y": 0,
            "roi_w": int(crop_w),
            "roi_h": int(crop_h),
        }


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_multires_dataloader(
    root: str | Path = DEFAULT_FULLRES_ROOT,
    split: str = "train",
    crop_size: int | str | tuple[int, int] | None = 256,
    batch_size: int = 8,
    augment: bool | None = None,
    crops_per_image: int = 1,
    eval_mode: str = "center",
    shuffle: bool | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
    max_samples: int | None = None,
) -> tuple[MultiResMoireDataset, DataLoader]:
    """Build a reproducible ``(MultiResMoireDataset, DataLoader)`` pair."""
    use_augment = (split == "train") if augment is None else bool(augment)
    use_shuffle = (split == "train") if shuffle is None else bool(shuffle)

    dataset = MultiResMoireDataset(
        root=root,
        split=split,
        crop_size=crop_size,
        augment=use_augment,
        crops_per_image=crops_per_image,
        eval_mode=eval_mode,
        seed=seed,
        max_samples=max_samples,
    )
    gen = torch.Generator()
    gen.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=use_shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=gen if use_shuffle else None,
    )
    return dataset, loader


__all__ = [
    "DEFAULT_FULLRES_ROOT",
    "MultiResMoireDataset",
    "compute_clamped_context_box",
    "create_multires_dataloader",
    "extract_roi",
    "paired_geometric_augment",
    "resolve_crop_hw",
]
