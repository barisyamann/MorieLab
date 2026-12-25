"""Build portable 256×256 FHDMi training and validation sets from local PNGs."""
import argparse
import hashlib
import itertools
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from config import PROJECT_ROOT
from prepare_real_classical import alignment, metrics, preview, scan

EXCLUDED = {"source": "06591", "target": "03076"}
SEED = 42
SIZE = 256
CITATION = "https://github.com/PKU-IMRE/FHDe2Net#download-the-fhdmi-dataset"


def coordinates(width, height):
    return [(x, y) for y in range(0, height - SIZE + 1, SIZE)
            for x in range(0, width - SIZE + 1, SIZE)]


def descriptor(image):
    gray = np.asarray(Image.fromarray(image).convert("L").resize((64, 36), Image.Resampling.LANCZOS)) / 255.0
    edges = np.concatenate([np.diff(gray, axis=axis).ravel() for axis in (0, 1)])
    small = np.asarray(Image.fromarray(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    def unit(values):
        centered = values.ravel() - values.mean()
        return centered / max(np.linalg.norm(centered), 1e-12)
    return unit(gray), unit(edges), small[:, 1:] > small[:, :-1], gray


def scene_groups(records):
    indexes = {row["PairID"]: i for i, row in enumerate(records)}
    parents = list(range(len(records)))
    links = []
    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index
    def merge(a, b, reason, **evidence):
        if a == b:
            return
        left, right = indexes[a], indexes[b]
        left, right = root(left), root(right)
        if left != right:
            parents[max(left, right)] = min(left, right)
        links.append({"Pair1": a, "Pair2": b, "Reason": reason, **evidence})
    owner = {}
    for row in records:
        item_id = row["PairID"]
        for field in ("SourcePixelHash", "TargetPixelHash"):
            tag = ("full", row[field])
            if tag in owner:
                merge(item_id, owner[tag], "exact_full_pixels")
            owner.setdefault(tag, item_id)
        for tag in row["PatchKeys"]:
            if tag in owner:
                merge(item_id, owner[tag], "exact_patch_pixels")
            owner.setdefault(tag, item_id)
    for left, right in itertools.combinations(records, 2):
        lum_a, edge_a, hash_a, gray_a = left["Descriptor"]
        lum_b, edge_b, hash_b, gray_b = right["Descriptor"]
        luminance = float(lum_a @ lum_b)
        edge = float(edge_a @ edge_b)
        hamming = int(np.count_nonzero(hash_a != hash_b))
        mae = float(np.abs(gray_a - gray_b).mean())
        close_id = abs(int(left["PairID"]) - int(right["PairID"])) <= 5
        if (luminance >= .93 and edge >= .72 and mae <= .10) or (
            luminance >= .88 and edge >= .60 and hamming <= 8 and mae <= .12
        ) or (close_id and luminance >= .88 and edge >= .65 and mae <= .12):
            merge(left["PairID"], right["PairID"], "near_scene", Luminance=luminance, Edge=edge,
                  Hamming=hamming, ThumbnailMAE=mae)
    groups = {row["PairID"]: "FHDMi_" + records[root(i)]["PairID"] for i, row in enumerate(records)}
    return groups, links


def split_groups(groups, validation_target):
    counts = pd.Series(groups).value_counts()
    keys = sorted(counts.index)
    random.Random(SEED).shuffle(keys)
    totals = {0: ()}
    for key in keys:
        for count, subset in list(totals.items()):
            totals.setdefault(int(count + counts[key]), (*subset, key))
    possibilities = [n for n in totals if 0 < n < len(groups)]
    if not possibilities:
        raise ValueError("A source-disjoint train/validation split requires at least two scene groups.")
    return set(totals[min(possibilities, key=lambda n: (abs(n - validation_target), n))])


def pixel_key(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def load_rgb(path):
    with Image.open(path) as handle:
        return np.asarray(handle)


def audit(root, output):
    tables = {}
    inventory = []
    for role in ("source", "target"):
        table = scan(root, role)
        table = table[table.Exists].copy()
        forced = table.ID.eq(EXCLUDED[role])
        table.loc[forced, "Valid"] = False
        table.loc[forced, "Reason"] = table.loc[forced, "Reason"].map(
            lambda value: "User excluded incomplete extraction" + (f"; {value}" if value else "")
        )
        inventory.append(table)
        tables[role] = {key: part for key, part in table[table.ID.ne("")].groupby("ID")}
    files = pd.concat(inventory, ignore_index=True)
    for field in ("SHA256", "PixelSHA256"):
        files[field + "_Duplicate"] = files[field].notna() & files.duplicated(field, keep=False)
    files.to_csv(output / "file_integrity.csv", index=False)
    files[~files.Valid].to_csv(output / "invalid_images.csv", index=False)
    print(files.groupby("Role").Valid.agg(["size", "sum"]).to_string(), flush=True)
    candidates = sorted(tables["source"].keys() & tables["target"].keys())
    records, resolutions = [], []
    for index, item_id in enumerate(candidates, 1):
        source, target = (tables[role][item_id] for role in ("source", "target"))
        both = {"PairID": item_id, "SourceCount": len(source), "TargetCount": len(target)}
        if len(source) != 1 or len(target) != 1:
            resolutions.append({**both, "Valid": False, "Reason": "Ambiguous numeric ID"})
            continue
        a, b = source.iloc[0], target.iloc[0]
        both.update(Original_Source_File=a.File, Original_Target_File=b.File,
                    SourceSHA256=a.SHA256, TargetSHA256=b.SHA256)
        if not (a.Valid and b.Valid):
            reason = "Invalid or excluded original"
        elif (a.Width, a.Height, a.Mode, a.BitDepth) != (1920, 1080, "RGB", 8) or (
            b.Width, b.Height, b.Mode, b.BitDepth
        ) != (1920, 1080, "RGB", 8):
            reason = "Dimension or channel mismatch against the 1920×1080 RGB8 protocol"
        else:
            reason = ""
        if reason:
            resolutions.append({**both, "Valid": False, "Reason": reason})
            continue
        x, y = load_rgb(a.File), load_rgb(b.File)
        geom = alignment(preview(x), preview(y), int(a.Width), int(a.Height))
        if geom["AlignmentStatus"] != "no_large_shift_detected":
            resolutions.append({**both, **geom, "Valid": False, "Reason": "Uncertain or suspect geometric alignment"})
            continue
        patch_keys = {
            ("patch", pixel_key(im[py:py+SIZE, px:px+SIZE]))
            for im in (x, y) for px, py in coordinates(int(a.Width), int(a.Height))
        }
        resolutions.append({**both, **geom, "Valid": True, "Reason": ""})
        records.append({**both, **geom, "SourcePixelHash": a.PixelSHA256, "TargetPixelHash": b.PixelSHA256,
                        "PatchKeys": patch_keys, "Descriptor": descriptor(y)})
        if index % 50 == 0:
            print(f"Paired audit {index}/{len(candidates)}", flush=True)
    pd.DataFrame(resolutions).to_csv(output / "pair_integrity.csv", index=False)
    return records, files, len(candidates)


def write_split(records, split, output):
    folder = output / split
    for part in ("clean", "corrupted"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    metadata = []
    for index, row in enumerate(records, 1):
        source, target = (load_rgb(row[key]) for key in ("Original_Source_File", "Original_Target_File"))
        for px, py in coordinates(1920, 1080):
            image_id = f"{row['PairID']}_y{py:04d}_x{px:04d}"
            x, y = (im[py:py+SIZE, px:px+SIZE] for im in (source, target))
            mse, psnr, ssim = metrics(x, y)
            for part, array in (("clean", y), ("corrupted", x)):
                Image.fromarray(array).save(folder / part / f"{image_id}.png", compress_level=1)
            metadata.append({
                "ID": image_id, **{key: row[key] for key in (
                    "SourceID", "SceneID", "Source_Image", "Original_Source_File",
                    "Original_Target_File", "Previous_Classical_Pilot",
                )},
                "Split": split, "Model": "real", "Severity": "unknown", "Patch_X": px, "Patch_Y": py,
                "Height": SIZE, "Width": SIZE, "MSE": mse, "PSNR_dB": psnr, "SSIM": ssim,
                "Parameters_JSON": "{}", "Provenance": "FHDMi local extract; official split membership unverified",
            })
        if index % 25 == 0:
            print(f"PNG patch export {split} {index}/{len(records)}", flush=True)
    pd.DataFrame(metadata).to_csv(folder / "metadata.csv", index=False)
    return len(metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "Downloads/FHDMi")
    args = parser.parse_args()
    output = PROJECT_ROOT / "data/real_v1"
    output.mkdir(exist_ok=False)
    pilot = pd.read_csv(PROJECT_ROOT / "data/real_v1_pilot/source_manifest.csv", dtype={"PairID": str})
    old_ids = set(pilot.PairID)
    records, files, candidate_count = audit(args.root, output)
    groups, links = scene_groups(records)
    pd.DataFrame(links, columns=["Pair1","Pair2","Reason","Luminance","Edge","Hamming","ThumbnailMAE"]).to_csv(
        output / "scene_links.csv", index=False)
    val = split_groups(groups, round(len(records) * 61 / 311))
    for row in records:
        item_id = row["PairID"]
        row.update(SourceID="FHDMi_" + item_id, SceneID=groups[item_id],
                   Source_Image=Path(row["Original_Source_File"]).name, Previous_Classical_Pilot=item_id in old_ids,
                   Split="validation" if groups[item_id] in val else "train")
    subsets = {split: [row for row in records if row["Split"] == split] for split in ("train", "validation")}
    def hashes(rows):
        return set(itertools.chain.from_iterable(row["PatchKeys"] for row in rows))
    if hashes(subsets["train"]) & hashes(subsets["validation"]):
        raise ValueError("Exact patch content leaks across splits.")
    manifest = pd.DataFrame([{k:v for k,v in row.items() if k not in ("Descriptor","PatchKeys")} for row in records])
    manifest.to_csv(output / "source_manifest.csv", index=False)
    counts = []
    for split, subset in subsets.items():
        patch_count = write_split(subset, split, output)
        assert patch_count == 28 * len(subset)
        counts.append({"Split": split, "SourcePairs": len(subset),
                       "SceneGroups": len({row["SceneID"] for row in subset}), "Patches": patch_count,
                       "PreviousClassicalPilotPairs": sum(row["Previous_Classical_Pilot"] for row in subset)})
    pd.DataFrame(counts).to_csv(output / "dataset_summary.csv", index=False)
    missing_previous = old_ids - set(manifest.PairID)
    counts_md = "\n".join(f"| {r['Split']} | {r['SourcePairs']} | {r['SceneGroups']} | {r['Patches']} | {r['PreviousClassicalPilotPairs']} |" for r in counts)
    (output / "integrity_report.md").write_text(f"""# FHDMi Real Dataset V1

The recursive inventory contains {int(files.Role.eq('source').sum())} source and {int(files.Role.eq('target').sum())} target PNGs. {candidate_count} numeric ID candidates, {len(records)} valid pairs. PNG CRC, full decode, 1920×1080 RGB8, file SHA-256 and pixel SHA-256 were checked. src_06591.png and tar_03076.png were excluded. Unusable files and pairs are in the CSV records. The full-image alignment scan used a downscaled luminance phase correlation and an edge correlation. Suspect or uncertain pairs are removed from the training candidates. No geometric transform was applied.

| Split | Source pairs | Scene groups | Patches | Previous classical pilot |
|---|---:|---:|---:|---:|
{counts_md}

With seed {SEED}, scene groups were split before the patches were written. Connected components were built from pixel SHA-256, equal patch hashes and 64×36 luminance and edge similarity. There is no source, group, exact full-content or exact patch overlap between train and validation. The near-scene scan is heuristic. Large framing or lighting changes may have split groups. Each pair contains 28 non-overlapping patches on the same 7×4 coordinate grid. The rightmost 128 and bottom 56 pixels fall outside the grid.

{len(old_ids) - len(missing_previous)}/{len(old_ids)} pairs from the old classical pilot list were flagged. Old IDs left out: {', '.join(sorted(missing_previous)) if missing_previous else 'none'}.

The FHDe2Net release defines separate training and testing distributions. This local extract has no official archive manifest or labels to verify split membership. Train/validation are local pilot splits. The official test set was not added and no test result was produced. [Official FHDe2Net repository]({CITATION}).
""")
    print(pd.DataFrame(counts).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
