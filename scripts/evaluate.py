"""Evaluation on the full TIP2018 test set (the numbers in section 6 of the report).

CNN / hybrid (GPU recommended; TTA, band metric, Fourier ablation for the hybrid):
    python scripts/evaluate.py model --ckpt checkpoints/hybrid_e4.pt --data <shard folder> --out results/hybrid_e4

Classical method (MSF_CRMD, MATLAB), reported every-tenth-image subset:
    python scripts/evaluate.py export --data <shard folder> --png tip_test_png_sub10 --stride 10
    (MATLAB)  main('tip2018', 'tip_test_png_sub10', 'outputs/classical')             # one output per mode
    python scripts/evaluate.py classical --data <shard folder> --results outputs/classical --mode full_dc --subset tip_test_png_sub10

Edge metrics (GMSD, GER, edge F1; CPU, models with TTA):
    python scripts/evaluate.py edge --data <shard folder> --subset tip_test_png_sub10 \
        --png "Classical_FullDC=outputs/classical/full_dc" --ckpt "CNN_E1=checkpoints/cnn_e1.pt" \
        --ckpt "Hybrid_E4=checkpoints/hybrid_e4.pt" --out results/edge
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluation as E  # noqa: E402
from src.data import ShardStore, read_manifest  # noqa: E402
from src.inference import load_model, restore  # noqa: E402


def edge(a):
    root = Path(a.data) / "test"
    man = {r["name"]: r for r in read_manifest(root / "manifest.csv")}
    names = sorted(p.stem for p in Path(a.subset).glob("*.png") if p.stem in man)
    store = ShardStore(root)
    pngs = {s.split("=", 1)[0]: Path(s.split("=", 1)[1]) for s in a.png}
    models = [(s.split("=", 1)[0], load_model(s.split("=", 1)[1])[0]) for s in a.ckpt]
    rows = []
    for k, n in enumerate(names):
        r = man[n]
        s, t = (np.array(v) for v in store.get(f"shard_{int(r['shard']):05d}", int(r["row"])))
        imgs = {"Input": s}
        imgs.update({lab: np.array(Image.open(d / f"{n}.png").convert("RGB")) for lab, d in pngs.items()})
        imgs.update({lab: restore(m, s, tta=True) for lab, m in models})
        rows += [{"name": n, "method": lab, **E.edge_scores(im, t)} for lab, im in imgs.items()]
        if (k + 1) % 100 == 0:
            print(k + 1, "/", len(names), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "edge_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = {"n": len(names)}
    for lab in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == lab]
        summ[lab] = {k: round(float(np.mean([r[k] for r in rr])), 4) for k in ("gmsd", "ger", "abs_log2_ger", "edge_f1")}
    (out / "edge_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model")
    m.add_argument("--ckpt", required=True)
    m.add_argument("--data", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--no-tta", action="store_true")
    m.add_argument("--limit", type=int, default=0, help=">0: only the first N test pairs (for a trial run)")
    x = sub.add_parser("export")
    x.add_argument("--data", required=True)
    x.add_argument("--png", required=True)
    x.add_argument("--stride", type=int, default=1, help="export every Nth image in sorted name order (10 for the reported classical subset)")
    c = sub.add_parser("classical")
    c.add_argument("--data", required=True)
    c.add_argument("--results", required=True)
    c.add_argument("--mode", nargs="+", default=["moire_only", "full_dc"])
    c.add_argument("--subset", default=None)
    e = sub.add_parser("edge")
    e.add_argument("--data", required=True)
    e.add_argument("--subset", required=True)
    e.add_argument("--png", action="append", default=[], help="LABEL=folder of <name>.png outputs")
    e.add_argument("--ckpt", action="append", default=[], help="LABEL=checkpoint")
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.cmd == "model":
        E.test_model(a.ckpt, a.data, a.out, tta=not a.no_tta, limit=a.limit)
    elif a.cmd == "export":
        E.export_test_pngs(a.data, a.png, a.stride)
    elif a.cmd == "classical":
        for mode in a.mode:
            E.score_classical(a.data, a.results, mode, a.subset)
    else:
        edge(a)


if __name__ == "__main__":
    main()
