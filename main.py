"""MoireLab terminal demosu: üç yöntemi aynı görüntüde çalıştırır ve karşılaştırır.

    python main.py                          # örnek bir TIP2018 görüntüsünde üç yöntem
    python main.py --sample image_test_part003_00003122
    python main.py --list                   # pakette bulunan 24 örnek
    python main.py --image ekran_fotografi.jpg
    python main.py --tta                    # raporlanan ayar: 4 çevirmenin ortalaması
    python main.py --all                    # 24 örneğin hepsinde üç yöntem: ortalama PSNR / SSIM
    python main.py --method hybrid          # yalnız bir yöntem (classical | cnn | hybrid)

Yöntemler:
  1. Klasik: MSF_CRMD, kendi FFT'mizle frekans alanında moiré bastırma + renk düzeltme (MATLAB,
     src/classical/). Örnekler için MATLAB çıktıları pakette hazır; kendi fotoğrafında MATLAB kuruluysa çalıştırılır.
  2. CNN (M3, E1): ton başlığı + doku U-Net'i (src/cnn/model.py), checkpoints/cnn_e1.pt
  3. Hibrit Fourier-CNN (final, E4): öğrenilebilir frekans maskesi + CNN (src/hybrid/), checkpoints/hybrid_e4.pt

Karşılaştırma görseli outputs/ klasörüne yazılır.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from src.data import Sample, protocol_256
from src.evaluation import psnr, ssim
from src.inference import load_model, restore, run_classical, stages

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "data" / "tip2018_sample"
CKPT = {"cnn": ROOT / "checkpoints" / "cnn_e1.pt", "hybrid": ROOT / "checkpoints" / "hybrid_e4.pt"}
NAMES = {"classical": "Klasik (MSF_CRMD)", "cnn": "CNN (E1)", "hybrid": "Hibrit (E4)"}
DEFAULT_SAMPLE = "image_test_part006_00006367"


def run_one(img, ref, name, methods, sample, show, tta=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = [("Giriş (moiré)", img, "")]
    hyb = None
    if "classical" in methods:
        out = sample.classical(name) if ref is not None else None
        note = "MATLAB, önceden hesaplandı"
        if out is None:
            out, note = run_classical(img)
        results.append((NAMES["classical"], out, note))
    for m in ("cnn", "hybrid"):
        if m in methods:
            model, _ = load_model(CKPT[m])
            st = stages(model, img)
            out, note = st["output"], f"CPU, {st['ms']:.0f} ms"
            if tta:  # raporlanan ayar: 4 çevirmenin ortalaması (aşama paneli tek geçişi gösterir)
                out, note = restore(model, img, True), "CPU, TTA"
            results.append((NAMES[m], out, note))
            if m == "hybrid":
                hyb = st
    if ref is not None:
        results.append(("Referans (temiz)", ref, ""))

    print(f"\n{name}")
    print(f"{'Yöntem':<22}{'PSNR (dB)':>10}{'Kazanç':>9}{'SSIM':>8}   Not")
    p_in = psnr(img, ref) if ref is not None else None
    for title, out, note in results:
        if out is None:
            print(f"{title:<22}{'-':>10}{'':>9}{'':>8}   {note}")
        elif ref is not None and not title.startswith("Referans"):
            p = psnr(out, ref)
            gain = "" if title.startswith("Giriş") else f"{p - p_in:+.2f}"
            print(f"{title:<22}{p:>10.2f}{gain:>9}{ssim(out, ref):>8.3f}   {note}")
        elif not title.startswith("Referans"):
            print(f"{title:<22}{'(referans yok)':>18}   {note}")

    shown = [r for r in results if r[1] is not None]
    rows = 2 if hyb else 1
    cols = max(len(shown), 5 if hyb else 0)
    fig, axes = plt.subplots(rows, cols, figsize=(2.7 * cols, 3.0 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, out, _) in zip(axes[0], shown):
        ax.imshow(out)
        if ref is not None and not title.startswith("Referans"):
            title += f"\n{psnr(out, ref):.2f} dB"
        ax.set_title(title, fontsize=9)
    if hyb:
        sp = hyb["spectrum"]
        panels = [("log |F| (kendi FFT'miz)", sp, dict(cmap="magma", vmin=np.percentile(sp, 1), vmax=np.percentile(sp, 99.9))),
                  (f"öğrenilen maske (min {hyb['mask'].min():.3f})", hyb["mask"],
                   dict(cmap="gray", vmin=np.percentile(hyb["mask"], 0.5), vmax=1)),
                  (f"maske sonrası (−{hyb['removed_energy_%']:.3f}% enerji)", hyb["filtered"], {}),
                  ("ton düzeltmesi (ToneHead)", hyb["tone"], {}),
                  ("çıktı (ton + doku)", hyb["output"], {})]
        for ax, (title, im, kw) in zip(axes[1], panels):
            ax.imshow(im, **kw)
            ax.set_title(title, fontsize=9)
        axes[1][0].text(-0.08, 0.5, "Hibrit aşamaları", transform=axes[1][0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=10)
    fig.tight_layout()
    path = ROOT / "outputs" / f"karsilastirma_{name}.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=130)
    print(f"\nGörsel: {path.relative_to(ROOT)}")
    if show:
        if sys.platform == "darwin":
            subprocess.run(["open", str(path)])
        else:
            plt.show()


def run_all(sample, methods, tta):
    """24 örnek üzerinde ortalamalar (tam test setindeki sonuçlar için bkz. results/summary.json)."""
    cols = {"Giriş": lambda n, x: x}
    if "classical" in methods:
        cols["Klasik: yalnız Fourier"] = lambda n, x: sample.classical(n, "moire_only")
        cols["Klasik: Fourier + renk"] = lambda n, x: sample.classical(n, "full_dc")
    for m in ("cnn", "hybrid"):
        if m in methods:
            model, _ = load_model(CKPT[m])
            cols[NAMES[m]] = (lambda mdl: lambda n, x: restore(mdl, x, tta))(model)
    rows = []
    for n in sample.names:
        x, y = sample.pair(n)
        for label, fn in cols.items():
            o = fn(n, x)
            rows.append({"image": n, "method": label, "psnr": psnr(o, y), "ssim": ssim(o, y)})
    print(f"\n{len(sample.names)} TIP2018 test örneği{' (TTA)' if tta else ''}")
    print(f"{'Yöntem':<26}{'PSNR (dB)':>10}{'Kazanç':>9}{'SSIM':>8}")
    p_in = np.mean([r["psnr"] for r in rows if r["method"] == "Giriş"])
    for label in cols:
        rr = [r for r in rows if r["method"] == label]
        p = np.mean([r["psnr"] for r in rr])
        gain = "" if label == "Giriş" else f"{p - p_in:+.2f}"
        print(f"{label:<26}{p:>10.2f}{gain:>9}{np.mean([r['ssim'] for r in rr]):>8.3f}")
    path = ROOT / "outputs" / "ornek_sonuclari.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nGörüntü bazında sonuçlar: {path.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sample", default=DEFAULT_SAMPLE, help="örnek adı (bkz. --list)")
    g.add_argument("--image", help="kendi ekran fotoğrafın (merkez 2/3 kırpılıp 256x256 yapılır)")
    g.add_argument("--all", action="store_true", help="24 örneğin hepsi, ortalama tablo")
    g.add_argument("--list", action="store_true")
    ap.add_argument("--method", choices=["classical", "cnn", "hybrid"], action="append",
                    help="yalnız bu yöntem(ler); varsayılan: üçü")
    ap.add_argument("--tta", action="store_true", help="CNN/hibrit çıktısı 4 çevirmenin ortalaması (raporlanan ayar)")
    ap.add_argument("--no-show", action="store_true", help="görseli açma, yalnız kaydet")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    methods = a.method or ["classical", "cnn", "hybrid"]
    sample = Sample(SAMPLE)
    if a.list:
        for n in sample.names:
            print(f"{n}   giriş PSNR {float(sample.rows[n]['psnr_in']):.2f} dB")
    elif a.all:
        run_all(sample, methods, a.tta)
    elif a.image:
        run_one(protocol_256(a.image), None, Path(a.image).stem, methods, sample, not a.no_show, a.tta)
    else:
        img, ref = sample.pair(a.sample)
        run_one(img, ref, a.sample, methods, sample, not a.no_show, a.tta)


if __name__ == "__main__":
    main()
