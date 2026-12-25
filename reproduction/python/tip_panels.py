"""Visual comparison panels for the TIP2018 report (runs locally, CPU is enough).

Columns: input | classical MSF_CRMD | one column per M3 run (TTA) | target.
Each example takes two rows: the full 256x256 frame and a 3x nearest-neighbour zoom of a
central crop (moire is only visible up close). PSNR is recomputed on 8-bit rounded outputs,
the same way as m3_tip.evaluate.

Examples come from the classical subset (the PNGs in --classical), ranked by the dPSNR of the
LAST --run in --pick-csv: best, median, worst and median among nearly clean inputs (psnr_in >= 25).

    python python/tip_panels.py --p256 data/tip2018_p256 \
        --classical outputs/tip2018_classical/full_dc \
        --run E1=ckpt/TIP_E1/best_ema.pt --run E2b=ckpt/TIP_E2b/best_ema.pt \
        --pick-csv ckpt/TIP_E2b/test_metrics_tta.csv --out docs/report/fig

Also writes spectra.png: log-magnitude spectra (luma) of input / last run / target for the
median example, and panels.csv with every PSNR shown.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3_tip as T  # noqa: E402

VERSION = "2026-12-21a"


def load_run(path, device):
    st = torch.load(path, map_location="cpu", weights_only=False)
    known = set(T.Config.__dataclass_fields__)
    cfg = T.Config(**{k: v for k, v in st.get("config", {}).items() if k in known})
    model = T.build_model(cfg)
    model.load_state_dict(st["ema"])
    return model.to(device).eval(), st.get("step")


@torch.inference_mode()
def run_tta(model, x, device):
    outs = []
    for dims in ([], [-1], [-2], [-1, -2]):
        xi = x.flip(dims) if dims else x
        o = T._forward(model, xi, device)
        outs.append(o.flip(dims) if dims else o)
    return torch.stack(outs).mean(0)


def psnr(a, b):
    mse = float((((a.astype(np.float64) - b.astype(np.float64)) / 255.0) ** 2).mean())
    return -10 * np.log10(max(mse, 1e-12))


LABELS = {
    "tr": {"input": "Girdi", "classical": "Klasik (Full DC)", "target": "Hedef", "ref": "referans"},
    "en": {"input": "Input", "classical": "Classical (Full DC)", "target": "Target", "ref": "reference",
           "en kötü": "worst", "orta": "median", "en iyi": "best", "temiz girdi": "nearly clean"},
}


def pick(csv_path, names, per_group):
    rows = [r for r in csv.DictReader(open(csv_path)) if r["name"] in names]
    rows.sort(key=lambda r: float(r["dpsnr"]))
    n = len(rows)
    m = n // 2
    groups = [("en kötü", rows[:per_group]),
              ("orta", rows[m - per_group // 2: m - per_group // 2 + per_group]),
              ("en iyi", rows[-per_group:][::-1])]
    clean = [r for r in rows if float(r["psnr_in"]) >= 25]
    if clean:
        c = len(clean) // 2
        groups.append(("temiz girdi", clean[c - per_group // 2: c - per_group // 2 + per_group]))
    return [(g, r["name"]) for g, rs in groups for r in rs]


def luma(a):
    a = a.astype(np.float64) / 255.0
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def log_spec(a):
    y = luma(a)
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(y - y.mean()))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p256", required=True)
    ap.add_argument("--classical", required=True, help="folder of <name>.png classical outputs")
    ap.add_argument("--run", action="append", required=True, help="LABEL=path/to/best_ema.pt")
    ap.add_argument("--pick-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--zoom", type=int, default=80, help="side of the central crop shown zoomed")
    ap.add_argument("--lang", choices=["tr", "en"], default="tr", help="figure labels")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = torch.device("cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cls_dir = Path(a.classical)
    runs = []
    for spec in a.run:
        label, path = spec.split("=", 1)
        model, step = load_run(path, device)
        runs.append((label, model))
        print(f"{label}: {path} (step {step})")

    root = Path(a.p256) / "test"
    man = {r["name"]: r for r in T._read_manifest(root / "manifest.csv")}
    store = T.ShardStore(root)
    names = {p.stem for p in cls_dir.glob("*.png")} & set(man)
    chosen = pick(a.pick_csv, names, a.per_group)

    L = LABELS[a.lang]
    cols = [L["input"], L["classical"]] + [l for l, _ in runs] + [L["target"]]
    nrow = 2 * len(chosen)
    fig, axes = plt.subplots(nrow, len(cols), figsize=(2.4 * len(cols), 2.5 * nrow))
    log = []
    spec_example = None
    for i, (group, name) in enumerate(chosen):
        r = man[name]
        s, t = store.get(f"shard_{int(r['shard']):05d}", int(r["row"]))
        s, t = np.array(s), np.array(t)
        x = T._to_t(s)[None]
        imgs = [s, np.array(Image.open(cls_dir / f"{name}.png").convert("RGB"))]
        for _, model in runs:
            o = run_tta(model, x, device)[0].permute(1, 2, 0).numpy()
            imgs.append((o * 255).round().clip(0, 255).astype(np.uint8))
        imgs.append(t)
        ps = [psnr(im, t) for im in imgs[:-1]]
        log.append({"group": group, "name": name, **{c: round(p, 2) for c, p in zip(cols, ps)}})
        if group == "orta" and spec_example is None:
            spec_example = (name, imgs[0], imgs[-2], imgs[-1])
        z = a.zoom
        y0 = x0 = (256 - z) // 2
        for j, (im, c) in enumerate(zip(imgs, cols)):
            ax, axz = axes[2 * i, j], axes[2 * i + 1, j]
            ax.imshow(im)
            ax.add_patch(plt.Rectangle((x0, y0), z, z, fill=False, ec="yellow", lw=0.8))
            crop = im[y0:y0 + z, x0:x0 + z].repeat(3, 0).repeat(3, 1)
            axz.imshow(crop, interpolation="nearest")
            title = c if i == 0 else ""
            sub = f"{ps[j]:.2f} dB" if j < len(ps) else L["ref"]
            ax.set_title(f"{title}\n{sub}" if title else sub, fontsize=8)
            for q in (ax, axz):
                q.set_xticks([]), q.set_yticks([])
        axes[2 * i, 0].set_ylabel(f"{L.get(group, group)}\n{name[-8:]}", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"panels_{a.lang}.png", dpi=130)
    plt.close(fig)

    with open(out / "panels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)

    if spec_example:
        name, si, so, st = spec_example
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
        specs = [log_spec(si), log_spec(so), log_spec(st)]
        vmax = max(np.percentile(sp, 99.8) for sp in specs)
        for ax, sp, c in zip(axes, specs, ["Girdi", f"M3 {runs[-1][0]}", "Hedef"]):
            ax.imshow(sp, cmap="magma", vmin=0, vmax=vmax)
            ax.set_title(c, fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
        fig.suptitle(f"Log genlik spektrumu (luma), {name}", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "spectra.png", dpi=130)
        plt.close(fig)
    print("wrote", out / "panels.png", out / "panels.csv", out / "spectra.png" if spec_example else "")


if __name__ == "__main__":
    main()
