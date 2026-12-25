"""Training of the CNN / hybrid model (Google Colab, A100). After training the test set is scored once.

    python scripts/train.py --exp cnn_e1        --data <TIP2018 shard folder> --out runs/cnn_e1
    python scripts/train.py --exp hybrid_stage1 --data <...> --out runs/hybrid_stage1
    python scripts/train.py --exp hybrid_e4     --data <...> --out runs/hybrid_e4 \
                            --init runs/hybrid_stage1/best_ema.pt

If the connection drops, the same command resumes where it stopped (out/last.pt). Settings: src/training.py: EXPERIMENTS.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import test_model  # noqa: E402
from src.training import EXPERIMENTS, Config, data_root, prepare_cache, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    ap.add_argument("--data", required=True, help="output of scripts/prepare_tip2018.py (train/ and test/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="", help="warm-start checkpoint (required for hybrid_e4)")
    ap.add_argument("--cache", default="/content/tip_p256", help="local copy of the shards")
    ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()
    if a.exp == "hybrid_e4" and not a.init:
        ap.error("hybrid_e4 starts from the hybrid stage-1 weights: --init runs/hybrid_stage1/best_ema.pt")
    cfg = Config(data_root=a.data, local_cache=a.cache, out_dir=a.out, init_from=a.init, **EXPERIMENTS[a.exp])
    prepare_cache(cfg)
    out = train(cfg)
    if not a.no_test:
        test_model(out / "best_ema.pt", data_root(cfg), out)


if __name__ == "__main__":
    main()
