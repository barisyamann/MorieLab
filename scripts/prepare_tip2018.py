"""Convert an extracted TIP2018 split into compact 256-px shards + QC manifest.

Protocol (ESDNet / MBCNN / DMCNN, CVMI-Lab/UHDM dataset/load_data.py):
    crop the central 2/3  (w/6 .. 5w/6, h/6 .. 5h/6)  then  PIL BILINEAR resize 256x256.
    train adds a random +-6 px (native) jitter to the crop box.

Stored output
    test  -> exactly the protocol 256x256 images (deterministic).
    train -> 264x264 at the same scale (crop box grown by 4 px-at-256 on each side);
             a random 256 crop of it reproduces the +-jitter (+-4 px at 256 scale,
             i.e. +-~6-12 px native).  A centre 256 crop of it is ~ the test protocol.

Layout under out_root/<split>/:
    shard_00000_src.npy, shard_00000_tgt.npy   uint8 [N, S, S, 3]  (np.load(mmap_mode='r'))
    manifest.csv                               one row per pair with QC columns
Resumable: complete shards are skipped.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

VERSION = "2026-12-18c"
SIZE = 256
TRAIN_PAD = 4  # pixels at 256 scale

FIELDS = ["split", "name", "shard", "row", "orig_w", "orig_h", "size_mismatch",
          "psnr_in", "shift_dy", "shift_dx", "shift_mag", "corr_peak",
          "mean_diff_r", "mean_diff_g", "mean_diff_b", "std_ratio",
          "tgt_std", "tgt_dhash", "src_dhash", "flags"]


# ----------------------------------------------------------------- protocol
def protocol_crop(im: Image.Image, w: int, h: int, pad_frac: float = 0.0) -> Image.Image:
    """Central-2/3 crop (box from target size w,h), optionally grown, resized."""
    l, t, r, b = int(w / 6), int(h / 6), int(w * 5 / 6), int(h * 5 / 6)
    if pad_frac:
        px, py = (r - l) * pad_frac, (b - t) * pad_frac
        box = (l - px, t - py, r + px, b + py)
        out = SIZE + 2 * TRAIN_PAD
        return im.resize((out, out), Image.BILINEAR, box=box)
    return im.crop((l, t, r, b)).resize((SIZE, SIZE), Image.BILINEAR)


# ----------------------------------------------------------------------- QC
def _gray(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def phase_shift(a, b):
    """Sub-pixel shift of b relative to a (phase correlation, Hann window)."""
    ga, gb = _gray(a), _gray(b)
    ga, gb = ga - ga.mean(), gb - gb.mean()
    win = np.outer(np.hanning(ga.shape[0]), np.hanning(ga.shape[1]))
    Fa, Fb = np.fft.fft2(ga * win), np.fft.fft2(gb * win)
    R = Fa * np.conj(Fb)
    R /= np.abs(R) + 1e-9
    c = np.real(np.fft.ifft2(R))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    H, W = c.shape

    def sub(cm, c0, cp):
        d = cm - 2 * c0 + cp
        return 0.0 if abs(d) < 1e-12 else 0.5 * (cm - cp) / d

    dy = iy + sub(c[(iy - 1) % H, ix], c[iy, ix], c[(iy + 1) % H, ix])
    dx = ix + sub(c[iy, (ix - 1) % W], c[iy, ix], c[iy, (ix + 1) % W])
    dy = dy - H if dy > H / 2 else dy
    dx = dx - W if dx > W / 2 else dx
    return float(dy), float(dx), float(c[iy, ix])


def dhash(a, n=8):
    g = np.asarray(Image.fromarray(a).convert("L").resize((n + 1, n), Image.BILINEAR), np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return "%016x" % int("".join("1" if x else "0" for x in bits), 2)


def qc(src, tgt):
    s, t = src.astype(np.float64) / 255, tgt.astype(np.float64) / 255
    mse = np.mean((s - t) ** 2)
    dy, dx, peak = phase_shift(s, t)
    md = s.mean((0, 1)) - t.mean((0, 1))
    return {
        "psnr_in": round(float(10 * np.log10(1 / max(mse, 1e-12))), 4),
        "shift_dy": round(dy, 3), "shift_dx": round(dx, 3),
        "shift_mag": round(float(np.hypot(dy, dx)), 3), "corr_peak": round(peak, 4),
        "mean_diff_r": round(float(md[0]), 4), "mean_diff_g": round(float(md[1]), 4),
        "mean_diff_b": round(float(md[2]), 4),
        "std_ratio": round(float(s.std() / max(t.std(), 1e-6)), 4),
        "tgt_std": round(float(t.std()), 4),
        "tgt_dhash": dhash(tgt), "src_dhash": dhash(src),
    }


def flags_of(r):
    f = []
    if r["size_mismatch"]:
        f.append("size_mismatch")
    if r["shift_mag"] > 1.5:
        f.append("misaligned")
    if r["tgt_std"] < 0.02:
        f.append("flat_target")
    if r["psnr_in"] < 10:
        f.append("very_low_psnr")
    return ";".join(f)


# ------------------------------------------------------------------- worker
def _process(args):
    root, name, split = args
    src_name = name
    tgt_name = name[: -len("source.png")] + "target.png"
    tgt_im = Image.open(Path(root) / "target" / tgt_name).convert("RGB")
    src_im = Image.open(Path(root) / "source" / src_name).convert("RGB")
    w, h = tgt_im.size  # protocol uses the target size for both
    pad = TRAIN_PAD / SIZE if split == "train" else 0.0
    t = np.asarray(protocol_crop(tgt_im, w, h, pad))
    s = np.asarray(protocol_crop(src_im, w, h, pad))
    o = TRAIN_PAD if split == "train" else 0
    core_s, core_t = s[o:o + SIZE, o:o + SIZE], t[o:o + SIZE, o:o + SIZE]
    row = {"split": split, "name": name[: -len("_source.png")],
           "orig_w": w, "orig_h": h, "size_mismatch": int(src_im.size != tgt_im.size)}
    row.update(qc(core_s, core_t))
    row["flags"] = flags_of(row)
    return s, t, row


def list_names(root):
    return sorted(f for f in os.listdir(Path(root) / "source") if f.endswith("_source.png"))


def prepare(root, out_root, split, shard_size=2000, workers=None, names=None, limit=None,
            subdir=None):
    """root: extracted dir with source/ and target/. split: 'train' or 'test'.
    subdir: optional batch folder under out_root/split (used by prepare_train_from_rar)."""
    assert split in ("train", "test")
    out = Path(out_root) / split / (subdir or "")
    out.mkdir(parents=True, exist_ok=True)
    names = list_names(root) if names is None else names
    tgt_have = set(os.listdir(Path(root) / "target"))
    missing = [n for n in names if n[: -len("source.png")] + "target.png" not in tgt_have]
    names = [n for n in names if n not in set(missing)]
    if limit:
        names = names[:limit]
    print(f"[{split}] {len(names)} pairs, {len(missing)} without target")
    man_path = out / "manifest.csv"
    done_rows = {}
    if man_path.exists():
        with open(man_path) as f:
            for r in csv.DictReader(f):
                done_rows.setdefault(int(r["shard"]), []).append(r)

    shards = [names[i:i + shard_size] for i in range(0, len(names), shard_size)]
    workers = workers or os.cpu_count()
    all_rows = []
    with ProcessPoolExecutor(workers) as ex:
        for k, chunk in enumerate(shards):
            fs, ft = out / f"shard_{k:05d}_src.npy", out / f"shard_{k:05d}_tgt.npy"
            if fs.exists() and ft.exists() and len(done_rows.get(k, [])) == len(chunk):
                all_rows += done_rows[k]
                print(f"  shard {k}: exists, skipped")
                continue
            res = list(ex.map(_process, [(str(root), n, split) for n in chunk], chunksize=16))
            S = np.stack([r[0] for r in res])
            T = np.stack([r[1] for r in res])
            for i, (_, _, row) in enumerate(res):
                row.update(shard=k, row=i)
                all_rows.append(row)
            np.save(str(fs) + ".tmp.npy", S)
            np.save(str(ft) + ".tmp.npy", T)
            os.replace(str(fs) + ".tmp.npy", fs)
            os.replace(str(ft) + ".tmp.npy", ft)
            _write_manifest(man_path, all_rows)
            nflag = sum(bool(r["flags"]) for r in all_rows)
            print(f"  shard {k}/{len(shards) - 1}: {len(chunk)} pairs, flagged so far {nflag}")
    _write_manifest(man_path, all_rows)
    summarize(man_path)
    return man_path


def _write_manifest(path, rows):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in FIELDS})
    os.replace(tmp, path)


def summarize(man_path):
    with open(man_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    ps = np.array([float(r["psnr_in"]) for r in rows])
    sh = np.array([float(r["shift_mag"]) for r in rows])
    md = np.array([[float(r[f"mean_diff_{c}"]) for c in "rgb"] for r in rows])
    from collections import Counter
    fl = Counter(f for r in rows for f in r["flags"].split(";") if f)
    dup = Counter(r["tgt_dhash"] for r in rows)
    out = {
        "n": len(rows),
        "psnr_in_mean": round(float(ps.mean()), 3),
        "psnr_in_pct": {p: round(float(np.percentile(ps, p)), 2) for p in (1, 5, 50, 95)},
        "shift_mag_pct": {p: round(float(np.percentile(sh, p)), 3) for p in (50, 90, 99)},
        "abs_mean_diff_median": [round(float(x), 4) for x in np.median(np.abs(md), 0)],
        "flags": dict(fl),
        "n_flagged": int(sum(bool(r["flags"]) for r in rows)),
        "dup_target_hash_groups": int(sum(1 for v in dup.values() if v > 1)),
        "dup_target_hash_pairs": int(sum(v for v in dup.values() if v > 1)),
    }
    import json
    (Path(man_path).parent / "summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


# ------------------------------------------------- train: batched from RAR
def rar_list(rar_first):
    """List members of ALL volumes: `-v` on the first volume, plus each volume on its own
    (plain `unrar lb part1.rar` lists only the first volume)."""
    import glob
    import subprocess
    out = set()
    r = subprocess.run(["unrar", "lb", "-v", str(rar_first)], capture_output=True, text=True)
    out.update(l.strip() for l in r.stdout.splitlines() if l.strip())
    stem = re.sub(r"\.part\d+\.rar$", "", str(rar_first))
    for vol in sorted(glob.glob(glob.escape(stem) + ".part*.rar")):
        r = subprocess.run(["unrar", "lb", vol], capture_output=True, text=True)
        out.update(l.strip() for l in r.stdout.splitlines() if l.strip())
    return sorted(out)


def rar_extract(rar_first, members, dest):
    import subprocess
    lst = Path(dest).parent / (Path(dest).name + "_list.txt")
    lst.write_text("\n".join(members) + "\n")
    subprocess.run(["unrar", "x", "-o+", "-idq", str(rar_first), f"@{lst}", str(dest) + "/"], check=True)


def prepare_train_from_rar(rar_first, out_root, batch_pairs=20000, tmp="/content/tip_train_tmp",
                           shard_size=2000, workers=None, lister=rar_list, extractor=rar_extract):
    """Extract `batch_pairs` pairs at a time from the multi-volume RAR, convert, delete.
    Output: out_root/train/bNN/{shard_*.npy, manifest.csv}. Re-run to resume."""
    import json
    import shutil
    members = lister(rar_first)
    members = [m.replace("\\", "/") for m in members]
    srcs = sorted(m for m in members if m.endswith("_source.png") and "/source/" in "/" + m)
    mset = set(members)
    pairs = []
    for m in srcs:
        t = ("/" + m).replace("/source/", "/target/")[1: -len("source.png")] + "target.png"
        if t in mset:
            pairs.append((m, t))
    prefix = ("/" + srcs[0]).rsplit("/source/", 1)[0].lstrip("/") if srcs else ""
    info = {"n_members": len(members), "n_source": len(srcs), "n_pairs": len(pairs),
            "prefix": prefix, "batch_pairs": batch_pairs,
            "n_batches": (len(pairs) + batch_pairs - 1) // batch_pairs}
    out_train = Path(out_root) / "train"
    out_train.mkdir(parents=True, exist_ok=True)
    (out_train / "rar_listing.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    for b in range(info["n_batches"]):
        chunk = pairs[b * batch_pairs:(b + 1) * batch_pairs]
        sub = f"b{b:02d}"
        man = out_train / sub / "manifest.csv"
        if man.exists():
            with open(man) as f:
                if sum(1 for _ in f) - 1 == len(chunk):
                    print(f"batch {sub}: done, skipped")
                    continue
        shutil.rmtree(tmp, ignore_errors=True)
        Path(tmp).mkdir(parents=True)
        extractor(rar_first, [m for p in chunk for m in p], tmp)
        names = [Path(s).name for s, _ in chunk]
        print(f"batch {sub}: extracted {len(chunk)} pairs")
        prepare(Path(tmp) / prefix, out_root, "train", shard_size=shard_size, workers=workers,
                names=names, subdir=sub)
        shutil.rmtree(tmp, ignore_errors=True)
    return info


def prepare_train_from_dir(root, out_root, batch_pairs=20000, shard_size=2000, workers=None):
    """Same batches (bNN) as prepare_train_from_rar, but from an already fully extracted
    directory (root/source, root/target). Avoids unrar's slow @list matching."""
    tgt_have = set(os.listdir(Path(root) / "target"))
    names = [n for n in list_names(root) if n[: -len("source.png")] + "target.png" in tgt_have]
    out_train = Path(out_root) / "train"
    out_train.mkdir(parents=True, exist_ok=True)
    nb = (len(names) + batch_pairs - 1) // batch_pairs
    print(f"[train-dir] {len(names)} pairs -> {nb} batches", flush=True)
    for b in range(nb):
        chunk = names[b * batch_pairs:(b + 1) * batch_pairs]
        sub = f"b{b:02d}"
        man = out_train / sub / "manifest.csv"
        if man.exists():
            with open(man) as f:
                if sum(1 for _ in f) - 1 == len(chunk):
                    print(f"batch {sub}: done, skipped", flush=True)
                    continue
        print(f"batch {sub}: {len(chunk)} pairs", flush=True)
        prepare(root, out_root, "train", shard_size=shard_size, workers=workers, names=chunk, subdir=sub)
    return nb


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="extracted directory containing source/ and target/")
    source.add_argument("--rar", type=Path, help="first volume of the training RAR archive")
    parser.add_argument("--out", type=Path, required=True, help="destination shard root")
    parser.add_argument("--shard-size", type=int, default=2000)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-pairs", type=int, default=20000)
    args = parser.parse_args()
    if args.rar and args.split != "train":
        parser.error("--rar is supported for the training split; extract the test archive first")
    if args.shard_size <= 0 or args.batch_pairs <= 0 or (args.workers is not None and args.workers <= 0):
        parser.error("shard size, batch size and workers must be positive")
    if args.root and not all((args.root / folder).is_dir() for folder in ("source", "target")):
        parser.error("--root must contain source/ and target/ directories")
    if args.rar:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="tip2018-train-") as tmp:
            prepare_train_from_rar(args.rar, args.out, args.batch_pairs, tmp,
                                   args.shard_size, args.workers)
    elif args.split == "train":
        prepare_train_from_dir(args.root, args.out, args.batch_pairs, args.shard_size, args.workers)
    else:
        prepare(args.root, args.out, "test", args.shard_size, args.workers)


if __name__ == "__main__":
    main()
