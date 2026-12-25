"""Inspect an extracted TIP2018 split (layout, pairing, image sizes, samples).

Read-only on the dataset. Writes report.json and sample_pairs.png to out_dir.

Usage (Colab):
    import tip2018_inspect as TI
    TI.inspect("/content/tip_test", "/content/drive/MyDrive/MoireLab/reports/tip2018_inspect")
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
ROLE_TOKENS = ["sourse", "source", "target", "moire", "clean", "input", "label",
               "src", "tar", "gt"]
_ROLE_RE = re.compile(r"(^|[_\-.])(" + "|".join(ROLE_TOKENS) + r")(?=$|[_\-.])")


def pair_key(stem: str) -> str:
    """Normalize a file stem so moire/clean files of one pair share a key."""
    s = stem.lower()
    s = _ROLE_RE.sub(r"\1", s)
    s = re.sub(r"[_\-.]+", "_", s).strip("_")
    return s


def walk(root: Path):
    dirs = {}
    for dp, _, fns in os.walk(root):
        imgs = [f for f in fns if Path(f).suffix.lower() in IMG_EXT]
        other = [f for f in fns if Path(f).suffix.lower() not in IMG_EXT]
        if imgs or other:
            rel = str(Path(dp).relative_to(root))
            dirs[rel] = {
                "n_images": len(imgs),
                "ext": dict(Counter(Path(f).suffix.lower() for f in imgs)),
                "n_other": len(other),
                "other_examples": sorted(other)[:5],
                "examples": sorted(imgs)[:5],
                "_files": sorted(imgs),
            }
    return dirs


def inspect(root, out_dir, n_size_sample=300, n_panel=4, seed=0):
    root, out_dir = Path(root), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    dirs = walk(root)

    # pairing: key -> {dir: filename}
    by_key = defaultdict(dict)
    for d, info in dirs.items():
        for f in info["_files"]:
            by_key[(str(Path(d).parent), pair_key(Path(f).stem))][d] = f
    combo = Counter(tuple(sorted(v.keys())) for v in by_key.values())
    complete = [(k, v) for k, v in by_key.items() if len(v) == 2]

    # image sizes on a random sample
    all_files = [(d, f) for d, info in dirs.items() for f in info["_files"]]
    sizes, modes, bad = Counter(), Counter(), []
    for d, f in rng.sample(all_files, min(n_size_sample, len(all_files))):
        try:
            with Image.open(root / d / f) as im:
                sizes[f"{im.size[0]}x{im.size[1]}"] += 1
                modes[im.mode] += 1
        except Exception as e:  # noqa: BLE001
            bad.append(f"{d}/{f}: {e}")

    # sample panel: each row = the two images of one pair, side by side
    rows = []
    for (_, key), v in rng.sample(complete, min(n_panel, len(complete))):
        ims = []
        for d in sorted(v):
            im = Image.open(root / d / v[d]).convert("RGB")
            w = round(im.size[0] * 256 / im.size[1])
            ims.append(np.asarray(im.resize((w, 256), Image.BICUBIC)))
        rows.append(np.concatenate(ims, axis=1))
    if rows:
        W = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 4), (0, W - r.shape[1]), (0, 0))) for r in rows]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "sample_pairs.png")

    report = {
        "root": str(root),
        "n_dirs_with_files": len(dirs),
        "n_images_total": len(all_files),
        "dirs": {d: {k: v for k, v in i.items() if k != "_files"} for d, i in dirs.items()},
        "pair_dir_combinations": {" + ".join(k): n for k, n in combo.most_common(10)},
        "n_complete_pairs": len(complete),
        "example_pairs": [{"key": k[1], **v} for k, v in complete[:5]],
        "size_sample": dict(sizes.most_common(15)),
        "mode_sample": dict(modes),
        "unreadable_in_sample": bad[:20],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ["n_images_total", "n_complete_pairs",
                      "pair_dir_combinations", "size_sample", "mode_sample"]}, indent=2))
    for d, i in report["dirs"].items():
        print(f"{d}: {i['n_images']} img {i['ext']} other={i['n_other']} e.g. {i['examples'][:3]}")
    return report
