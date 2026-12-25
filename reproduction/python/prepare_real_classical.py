"""Audit the available FHDMi extracts and materialize deterministic paired patches."""
import argparse
import hashlib
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, shift
from skimage.metrics import structural_similarity
from skimage.registration import phase_cross_correlation

from config import PROJECT_ROOT

OUT = PROJECT_ROOT / "outputs/real_classical_benchmark_v1/dataset_audit"
PILOT = PROJECT_ROOT / "data/real_v1_pilot"
ARCHIVE_NOTE = "Local first-part FHDMi train extracts"
SPECIAL = {"source": "05420", "target": "10029"}
PNG = b"\x89PNG\r\n\x1a\n"


def scan(root, role):
    prefix = "src" if role == "source" else "tar"
    rows = []
    for path in sorted((root / role).rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        match = re.fullmatch(rf"{prefix}_(\d+)\.png", path.name, re.IGNORECASE)
        row = {"Role": role, "ID": f"{int(match[1]):05d}" if match else "",
               "File": str(path.resolve()), "Bytes": path.stat().st_size,
               "Exists": True, "Valid": False, "Reason": ""}
        try:
            with path.open("rb") as file:
                header = file.read(29)
                file.seek(0)
                row["SHA256"] = hashlib.file_digest(file, "sha256").hexdigest()
            if header[:8] != PNG or header[12:16] != b"IHDR":
                raise ValueError("missing PNG signature or IHDR")
            width, height, depth, color_type = struct.unpack(">IIBB", header[16:26])
            row.update(Width=width, Height=height, BitDepth=depth, PNGColorType=color_type)
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise ValueError("format is not PNG")
                image.verify()
            with Image.open(path) as image:
                image.load()
                row["Channels"] = len(image.getbands())
                row["Mode"] = image.mode
                row["PixelSHA256"] = hashlib.sha256(image.tobytes()).hexdigest()
                row["Valid"] = True
        except (ValueError, OSError, SyntaxError, struct.error) as error:
            row["Reason"] = str(error)
        rows.append(row)
    if not any(row["ID"] == SPECIAL[role] for row in rows):
        rows.append({"Role": role, "ID": SPECIAL[role], "File": "", "Bytes": 0,
                     "Exists": False, "Valid": False, "Reason": "File absent in recursive inventory"})
    return pd.DataFrame(rows)


def metrics(source, target):
    a = source.astype(np.float64) / 255
    b = target.astype(np.float64) / 255
    error = float(np.mean((a - b) ** 2))
    return error, -10 * np.log10(error) if error > 0 else np.inf, structural_similarity(
        a, b, data_range=1, channel_axis=-1, gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False,
    )


def preview(image):
    image = Image.fromarray(image).convert("L")
    image.thumbnail((320, 320), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / denom) if denom > 0 else np.nan


def alignment(a, b, width, height):
    window = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    smooth_a, smooth_b = gaussian_filter(a, 1), gaussian_filter(b, 1)
    offset, _, _ = phase_cross_correlation(
        (smooth_b - smooth_b.mean()) * window, (smooth_a - smooth_a.mean()) * window,
        upsample_factor=4, normalization=None,
    )
    edge_a = gaussian_filter(a, 1) - gaussian_filter(a, 3)
    edge_b = gaussian_filter(b, 1) - gaussian_filter(b, 3)
    before = correlation(edge_a, edge_b)
    after = correlation(shift(edge_a, offset, order=1, mode="nearest"), edge_b)
    delta_y, delta_x = offset * [height / a.shape[0], width / a.shape[1]]
    uncertain = not np.isfinite(before) or before < .25
    flagged = bool(np.hypot(delta_x, delta_y) > 8 and after > before + .03)
    return dict(EstimatedShiftX=float(delta_x), EstimatedShiftY=float(delta_y),
                EdgeCorrelation=before, AlignedEdgeCorrelation=after,
                AlignmentStatus="suspect_shift" if flagged else ("uncertain" if uncertain else "no_large_shift_detected"))


def coordinates(width, height, size=256):
    grid = [(x * size, y * size) for y in range(height // size)
            for x in (range(width // size) if y % 2 == 0 else reversed(range(width // size)))]
    if len(grid) < 8:
        raise ValueError("Image has fewer than eight complete non-overlapping tiles.")
    return [grid[i] for i in np.rint(np.linspace(0, len(grid) - 1, 8)).astype(int)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "Downloads/FHDMi")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "dataset_integrity_report.md").exists():
        raise FileExistsError("Dataset audit already completed.")
    if not all((args.root / role).is_dir() for role in SPECIAL):
        raise FileNotFoundError(args.root)
    tables = {role: scan(args.root, role) for role in SPECIAL}
    inventory = pd.concat(tables.values(), ignore_index=True)
    for column in ("SHA256", "PixelSHA256"):
        inventory[column + "_Duplicate"] = inventory[column].notna() & inventory.duplicated(column, keep=False)
    inventory.to_csv(OUT / "dataset_integrity.csv", index=False)
    invalid = inventory[~inventory.Valid]
    invalid.to_csv(OUT / "invalid_images.csv", index=False)
    matches = []
    for role in SPECIAL:
        identified = tables[role].query("ID != '' and Exists")
        tables[role] = {item_id: part for item_id, part in identified.groupby("ID")}
    common = sorted((tables["source"].keys() & tables["target"].keys()) & set(inventory[inventory.Exists].ID))
    full, patches, alignment_rows, manifest = [], [], [], []
    for split in ("full_resolution", "patches_256"):
        for group in ("clean", "corrupted"):
            (PILOT / split / group).mkdir(parents=True, exist_ok=True)
    for item_id in common:
        left, right = (tables[role][item_id] for role in SPECIAL)
        record = {"ID": item_id, "SourceCount": len(left), "TargetCount": len(right), "Valid_Pair": False}
        if len(left) != 1 or len(right) != 1:
            matches.append({**record, "Reason": "Ambiguous numeric ID"})
            continue
        src, tar = left.iloc[0], right.iloc[0]
        record.update(SourceFile=src.File, TargetFile=tar.File, SourceWidth=src.Width, SourceHeight=src.Height,
                      TargetWidth=tar.Width, TargetHeight=tar.Height)
        source_hash = src.get("SHA256")
        target_hash = tar.get("SHA256")
        if not src.Valid or not tar.Valid:
            reason = "At least one original missing or corrupt"
        elif (src.Width, src.Height) != (tar.Width, tar.Height):
            reason = "Dimension mismatch"
        elif (src.Mode, tar.Mode, src.BitDepth, tar.BitDepth) != ("RGB", "RGB", 8, 8):
            reason = "Outside audited 8-bit RGB protocol"
        else:
            reason = ""
        matches.append({**record, "Valid_Pair": not reason, "Reason": reason})
        if reason:
            continue
        with Image.open(src.File) as file:
            x = np.asarray(file)
        with Image.open(tar.File) as file:
            y = np.asarray(file)
        height, width = x.shape[:2]
        a, b = preview(x), preview(y)
        align = alignment(a, b, width, height)
        alignment_rows.append({"ID": item_id, **align})
        if len(alignment_rows) <= 5 or align["AlignmentStatus"] != "no_large_shift_detected":
            overlay = np.dstack((b, a, b))
            (OUT / "overlays").mkdir(exist_ok=True)
            Image.fromarray(np.asarray(np.clip(overlay, 0, 1) * 255, dtype=np.uint8)).save(OUT / "overlays" / f"{item_id}.png")
        source_id = "SCENE_" + tar.PixelSHA256[:16]
        base = dict(SourceID=source_id, PairID=item_id, Original_Source_File=src.File,
                    Original_Target_File=tar.File, Dataset="FHDMi", Channels=3, Valid_Pair=True,
                    Model="real", Severity="unknown", Provenance=ARCHIVE_NOTE, **align)
        manifest.append({**base, "SourceSHA256": source_hash, "TargetSHA256": target_hash,
                         "TargetPixelSHA256": tar.PixelSHA256})
        err, psnr, ssim = metrics(x, y)
        full.append({**base, "ID": item_id, "Width": width, "Height": height,
                     "Input_MSE": err, "Input_PSNR": psnr, "Input_SSIM": ssim,
                     "Patch_X": 0, "Patch_Y": 0, "Patch_Size": ""})
        for group, file in (("clean", tar.File), ("corrupted", src.File)):
            link = PILOT / "full_resolution" / group / f"{item_id}.png"
            if not link.is_symlink():
                link.symlink_to(file)
            elif str(link.readlink()) != file:
                raise ValueError(f"Existing full image link differs: {link}")
        for number, (px, py) in enumerate(coordinates(width, height), 1):
            patch_id = f"{item_id}p{number:02d}"
            xx = x[py:py + 256, px:px + 256]
            yy = y[py:py + 256, px:px + 256]
            err, psnr, ssim = metrics(xx, yy)
            patches.append({**base, "ID": patch_id, "Width": 256, "Height": 256,
                            "Input_MSE": err, "Input_PSNR": psnr, "Input_SSIM": ssim,
                            "Patch_X": px, "Patch_Y": py, "Patch_Size": 256, "Patch_Number": number})
            for group, image in (("clean", yy), ("corrupted", xx)):
                Image.fromarray(image).save(PILOT / "patches_256" / group / f"{patch_id}.png")
    if not full:
        raise ValueError("No compatible FHDMi pairs were found.")
    for name, rows in (("matched_pairs", matches), ("alignment_analysis", alignment_rows)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    for split, rows in (("full_resolution", full), ("patches_256", patches)):
        pd.DataFrame(rows).to_csv(PILOT / split / "metadata.csv", index=False)
    pd.DataFrame(manifest).to_csv(PILOT / "source_manifest.csv", index=False)
    scene_count = len({row["SourceID"] for row in full})
    audit = pd.DataFrame(alignment_rows)
    dimensions = ", ".join(f"{w}×{h}" for w, h in sorted({(row["Width"], row["Height"]) for row in full}))
    flagged = int(audit.AlignmentStatus.eq("suspect_shift").sum())
    uncertain = int(audit.AlignmentStatus.eq("uncertain").sum())
    summary = {"CandidatePairs": len(common), "ValidPairs": len(full), "SceneGroups": scene_count,
               "Patches": len(patches), "AlignmentSuspect": flagged, "AlignmentUncertain": uncertain}
    pd.DataFrame([summary]).to_csv(PILOT / "dataset_summary.csv", index=False)
    exceptions = ", ".join(f"{row.Role} {row.ID}: {row.Reason}" for row in invalid.itertuples())
    source_count = int((inventory.Role.eq("source") & inventory.Exists).sum())
    target_count = int((inventory.Role.eq("target") & inventory.Exists).sum())
    (OUT / "dataset_integrity_report.md").write_text(f"""# FHDMi real pilot data audit

A recursive scan found {source_count} source and {target_count} target PNGs. PNG signature, IHDR, integrity and full decode were checked separately. {len(common)} candidate pairs were found by numeric ID, and {len(full)} pairs met the 8-bit RGB and equal-size conditions. Measured sizes: {dimensions}. File and decoded-pixel SHA-256 values and duplicate flags are in the inventory CSV.

Faulty or missing records ({len(invalid)}): {exceptions if exceptions else 'none'}.

A smoothed low-resolution luminance phase correlation and a band-pass edge correlation scanned for possible shifts in native pixels. {flagged} suspected shifts and {uncertain} uncertain pairs. This diagnosis does not guarantee geometric alignment. No warp or resize was applied to the pairs. Suspect records were flagged and not removed from the main comparison. Example luminance overlays are under `overlays/`.

{scene_count} source groups were defined by exact clean-pixel SHA-256. Similar scenes can appear in different reference files, and this method does not merge near-duplicates. From each consistent pair, eight matching 256×256 patches were taken at the original coordinates. Total {len(patches)} patch pairs. No image content or metric other than the coordinates was used for the selection.

The source is the FHDMi train subset from the first locally available archive parts. The full-resolution directory contains symbolic links to the original files. Patch files are standalone PNG files.
""")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
