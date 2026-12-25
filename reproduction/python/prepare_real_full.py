"""Build the full-resolution (1920x1080 RGB) FHDMi dataset under ``data/real_full/``.

Preserves:
    - Exact 310 accepted pairs from ``data/real_v1/source_manifest.csv`` (249 train, 61 val).
    - Exact scene groupings and excluded files (no resize, no crop, byte-exact PNG copy).
    - Exact 1-to-1 coordinate mapping with all 8,680 ``data/real_v1`` 256x256 patches.
    - Full integrity verification: 1920x1080 RGB decode, SHA-256 match against source
      manifest, and zero SourceID / SceneID / hash leakage between train and validation.

Does NOT modify ``data/real_v1/``, MATLAB files, checkpoints, or existing Colab packages.

Usage:
    python python/prepare_real_full.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_V1_DIR = PROJECT_ROOT / "data" / "real_v1"
REAL_FULL_DIR = PROJECT_ROOT / "data" / "real_full"
EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_png_rgb_fullres(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as img:
        img.load()
        width, height = img.size
        mode = img.mode
    if (width, height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
        raise ValueError(
            f"Unexpected resolution for {path}: {(width, height)} != {(EXPECTED_WIDTH, EXPECTED_HEIGHT)}"
        )
    if mode != "RGB":
        raise ValueError(f"Unexpected color mode for {path}: {mode!r} != 'RGB'")
    return width, height, mode


def build_real_full(
    real_v1_dir: Path = REAL_V1_DIR,
    output_dir: Path = REAL_FULL_DIR,
) -> dict[str, object]:
    src_manifest_path = real_v1_dir / "source_manifest.csv"
    if not src_manifest_path.is_file():
        raise FileNotFoundError(f"Missing real_v1 source manifest: {src_manifest_path}")

    src_df = pd.read_csv(
        src_manifest_path,
        dtype={"PairID": str, "SourceID": str, "SceneID": str, "Split": str},
        keep_default_na=False,
    )
    if len(src_df) != 310:
        raise ValueError(f"Expected 310 accepted pairs in source_manifest.csv, got {len(src_df)}.")

    split_counts = src_df["Split"].value_counts().to_dict()
    if split_counts.get("train") != 249 or split_counts.get("validation") != 61:
        raise ValueError(f"Unexpected train/validation counts: {split_counts}")

    # Create split directories
    for split in ("train", "validation"):
        (output_dir / split / "clean").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "corrupted").mkdir(parents=True, exist_ok=True)

    full_rows: list[dict[str, object]] = []
    split_meta_rows: dict[str, list[dict[str, object]]] = {"train": [], "validation": []}

    for _, row in src_df.iterrows():
        pair_id = str(row["PairID"]).strip()
        source_id = str(row["SourceID"]).strip()
        scene_id = str(row["SceneID"]).strip()
        split = str(row["Split"]).strip()
        orig_src = Path(str(row["Original_Source_File"]))
        orig_tar = Path(str(row["Original_Target_File"]))
        expected_src_sha = str(row["SourceSHA256"]).strip()
        expected_tar_sha = str(row["TargetSHA256"]).strip()

        if not orig_src.is_file():
            raise FileNotFoundError(f"Original source PNG missing: {orig_src}")
        if not orig_tar.is_file():
            raise FileNotFoundError(f"Original target PNG missing: {orig_tar}")

        dst_corrupted = output_dir / split / "corrupted" / f"{pair_id}.png"
        dst_clean = output_dir / split / "clean" / f"{pair_id}.png"

        # Copy without re-encoding, resizing, or cropping
        if not dst_corrupted.exists() or sha256_file(dst_corrupted) != expected_src_sha:
            shutil.copy2(orig_src, dst_corrupted)
        if not dst_clean.exists() or sha256_file(dst_clean) != expected_tar_sha:
            shutil.copy2(orig_tar, dst_clean)

        # Verify byte-level SHA-256 and exact 1920x1080 RGB8 decode
        actual_src_sha = sha256_file(dst_corrupted)
        actual_tar_sha = sha256_file(dst_clean)
        if actual_src_sha != expected_src_sha:
            raise ValueError(
                f"Source SHA-256 mismatch for {pair_id}: {actual_src_sha} != {expected_src_sha}"
            )
        if actual_tar_sha != expected_tar_sha:
            raise ValueError(
                f"Target SHA-256 mismatch for {pair_id}: {actual_tar_sha} != {expected_tar_sha}"
            )

        sw, sh, smode = verify_png_rgb_fullres(dst_corrupted)
        tw, th, tmode = verify_png_rgb_fullres(dst_clean)
        assert (sw, sh, smode) == (tw, th, tmode) == (EXPECTED_WIDTH, EXPECTED_HEIGHT, "RGB")

        rel_corrupted = f"{split}/corrupted/{pair_id}.png"
        rel_clean = f"{split}/clean/{pair_id}.png"

        full_rows.append(
            {
                "PairID": pair_id,
                "SourceID": source_id,
                "SceneID": scene_id,
                "Split": split,
                "Corrupted_Path": rel_corrupted,
                "Clean_Path": rel_clean,
                "Width": sw,
                "Height": sh,
                "Mode": smode,
                "SourceSHA256": actual_src_sha,
                "TargetSHA256": actual_tar_sha,
                "SourcePixelHash": str(row["SourcePixelHash"]),
                "TargetPixelHash": str(row["TargetPixelHash"]),
                "Original_Source_File": str(orig_src),
                "Original_Target_File": str(orig_tar),
                "Source_Image": str(row["Source_Image"]),
                "AlignmentStatus": str(row["AlignmentStatus"]),
                "Previous_Classical_Pilot": bool(row["Previous_Classical_Pilot"]),
            }
        )

        # Split metadata.csv compatible with existing MoireDataset conventions
        split_meta_rows[split].append(
            {
                "ID": pair_id,
                "PairID": pair_id,
                "SourceID": source_id,
                "SceneID": scene_id,
                "Split": split,
                "Model": "real",
                "Severity": "unknown",
                "Height": sh,
                "Width": sw,
                "Corrupted_Path": rel_corrupted,
                "Clean_Path": rel_clean,
                "SourceSHA256": actual_src_sha,
                "TargetSHA256": actual_tar_sha,
                "Previous_Classical_Pilot": bool(row["Previous_Classical_Pilot"]),
                "Provenance": "FHDMi full-resolution local extract; official split membership unverified",
            }
        )

    full_df = pd.DataFrame(full_rows)

    # Leakage checks between train and validation
    tr = full_df[full_df["Split"] == "train"]
    va = full_df[full_df["Split"] == "validation"]
    leakage = {
        "pair_id_overlap": len(set(tr["PairID"]) & set(va["PairID"])),
        "source_id_overlap": len(set(tr["SourceID"]) & set(va["SourceID"])),
        "scene_id_overlap": len(set(tr["SceneID"]) & set(va["SceneID"])),
        "source_sha256_overlap": len(set(tr["SourceSHA256"]) & set(va["SourceSHA256"])),
        "target_sha256_overlap": len(set(tr["TargetSHA256"]) & set(va["TargetSHA256"])),
        "source_pixel_hash_overlap": len(set(tr["SourcePixelHash"]) & set(va["SourcePixelHash"])),
        "target_pixel_hash_overlap": len(set(tr["TargetPixelHash"]) & set(va["TargetPixelHash"])),
    }
    if any(v != 0 for v in leakage.values()):
        raise ValueError(f"Leakage detected between train and validation: {leakage}")

    # Save master manifest and per-split metadata.csv
    full_manifest_path = output_dir / "full_manifest.csv"
    full_df.to_csv(full_manifest_path, index=False)
    for split in ("train", "validation"):
        pd.DataFrame(split_meta_rows[split]).to_csv(
            output_dir / split / "metadata.csv", index=False
        )

    # Link all 8,680 real_v1 256x256 patch coordinates to their parent full-resolution pairs
    by_source_id = full_df.set_index("SourceID")
    patch_map_rows: list[dict[str, object]] = []
    for split in ("train", "validation"):
        p_meta = pd.read_csv(
            real_v1_dir / split / "metadata.csv",
            dtype={"ID": str, "SourceID": str, "SceneID": str, "Split": str},
            keep_default_na=False,
        )
        for _, prow in p_meta.iterrows():
            sid = str(prow["SourceID"])
            parent = by_source_id.loc[sid]
            if str(parent["Split"]) != split:
                raise ValueError(f"Split mismatch for patch {prow['ID']}: {split} vs {parent['Split']}")
            px, py = int(prow["Patch_X"]), int(prow["Patch_Y"])
            pw, ph = int(prow["Width"]), int(prow["Height"])
            if not (0 <= px < px + pw <= EXPECTED_WIDTH and 0 <= py < py + ph <= EXPECTED_HEIGHT):
                raise ValueError(f"Out-of-bounds patch coords for {prow['ID']}: ({px},{py},{pw},{ph})")
            patch_map_rows.append(
                {
                    "Patch_ID": str(prow["ID"]),
                    "PairID": str(parent["PairID"]),
                    "SourceID": sid,
                    "SceneID": str(parent["SceneID"]),
                    "Split": split,
                    "Patch_X": px,
                    "Patch_Y": py,
                    "Patch_Width": pw,
                    "Patch_Height": ph,
                    "Full_Width": EXPECTED_WIDTH,
                    "Full_Height": EXPECTED_HEIGHT,
                    "Corrupted_Path": str(parent["Corrupted_Path"]),
                    "Clean_Path": str(parent["Clean_Path"]),
                }
            )

    patch_map_df = pd.DataFrame(patch_map_rows)
    patch_map_path = output_dir / "patch_grid_mapping.csv"
    patch_map_df.to_csv(patch_map_path, index=False)

    summary = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_root": str(output_dir),
        "total_pairs": len(full_df),
        "train_pairs": len(tr),
        "validation_pairs": len(va),
        "train_scenes": int(tr["SceneID"].nunique()),
        "validation_scenes": int(va["SceneID"].nunique()),
        "resolution": f"{EXPECTED_WIDTH}x{EXPECTED_HEIGHT}",
        "color_mode": "RGB",
        "linked_real_v1_patches": len(patch_map_df),
        "linked_train_patches": int((patch_map_df["Split"] == "train").sum()),
        "linked_validation_patches": int((patch_map_df["Split"] == "validation").sum()),
        "leakage_checks": leakage,
        "full_manifest_sha256": sha256_file(full_manifest_path),
        "patch_grid_mapping_sha256": sha256_file(patch_map_path),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    report = (
        "# FHDMi Real Full-Resolution Dataset (`data/real_full`)\n\n"
        f"- **Created:** `{summary['created_at']}`\n"
        f"- **Resolution:** `{EXPECTED_WIDTH}×{EXPECTED_HEIGHT}` RGB8 (no resize, no crop, byte-exact PNG copies)\n"
        f"- **Total Pairs:** `{summary['total_pairs']}` (`train = {summary['train_pairs']}`, `validation = {summary['validation_pairs']}`)\n"
        f"- **Scene Groups:** `train = {summary['train_scenes']}`, `validation = {summary['validation_scenes']}`\n"
        f"- **Linked `real_v1` 256×256 Patches:** `{summary['linked_real_v1_patches']}` (`train = {summary['linked_train_patches']}`, `validation = {summary['linked_validation_patches']}`)\n"
        f"- **Leakage Checks (PairID / SourceID / SceneID / SHA-256 / PixelHash):** ALL `0`\n"
        f"- **Excluded Images Preserved:** `src_06591.png`, `tar_03076.png` and all previously rejected candidates remain excluded.\n"
    )
    (output_dir / "integrity_report.md").write_text(report, encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = build_real_full()
    print(json.dumps(res, indent=2))
