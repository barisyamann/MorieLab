# Original experiment sources

This directory is the development source snapshot used to support the CENG471 report. The original repository revision is `1270d82dbf2ea9a953ae5552e115681c53664258`. Original code and saved experiment records were copied from the local development repository. The compact application in the parent directory remains the normal live-demo entry point.

## Synthetic V3 and classical experiments

The BSDS500 images and source assignments in `data/raw_v3/` belong to the original [Berkeley dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html). The earlier V2 test source images and metadata are included for the original leakage check. `reference_manifests/synthetic_v3/` contains the original generation and split records. The synthetic images and per-pair arrays can be generated from those inputs.

From this directory in MATLAB (the working directory for the historical MATLAB scripts):

```matlab
setup
main('dataset-v3', fullfile(pwd,'data','raw_v3'), fullfile(pwd,'data','synthetic_v3'), 2026);
validate_dataset_v3(fullfile(pwd,'data','synthetic_v3'));
benchmark_classical_v6(fullfile(pwd,'data','synthetic_v3'),'quick');
benchmark_classical_v6(fullfile(pwd,'data','synthetic_v3'),'full');
```

The original benchmark records are under `../results/synthetic_classical/`. Earlier theoretical implementations are in `matlab/adaptive/`, `matlab/filters/`, `matlab/degradation/`, `matlab/pipeline/` and `matlab/experiments/`.

## Frozen synthetic deep-model test

Python 3.14.3 was used for local measurements. The historical dependency list is `python/requirements.txt`. Use an environment with these dependencies and CUDA or CPU as appropriate. After generating the data above, run from this directory:

```bash
python python/evaluate_frozen_test.py --device cpu --output outputs/synthetic_recheck
```

The two exact checkpoint files and frozen profiles used by `evaluate_frozen_test.py` are included at their original relative paths, and their SHA-256 hashes match the original profiles. The original 240-pair results, per-image metrics and bootstrap intervals are in `outputs/hybrid_optimization/synthetic_test/` and `../results/synthetic_deep/`. Earlier training and loss experiments are implemented in `python/train.py`, `python/optimize_hybrid.py`, `python/phase2.py`, `python/phase2_validation.py` and `python/phase2_finalization.py`. Some older exploratory training checkpoints are required to replay all optimization runs from their original intermediate state.

## TIP2018 intermediate models and reference

Prepare the full train/test shards with the parent package's `scripts/prepare_tip2018.py` using the [TIP2018 archive mirror](https://huggingface.co/datasets/zxbsmk/TIP-2018). For the original intermediate experiments, run the following from this directory using Python with `python/` on its import path. Replace the data root and output path with your local paths. Training the original networks requires substantial compute; the full data and E2a/E3 weights are not included.

```bash
PYTHONPATH=python python - <<'PY'
import m3_tip as T
for name, settings in [('E2a', dict(tone_gate=True, identity_p=0.1)),
                       ('E3', dict(fourier_front=True))]:
    cfg = T.Config(data_root='/path/to/p256', local_cache='/path/to/cache',
                   out_dir=f'outputs/TIP_{name}', resume='auto', **settings)
    T.train(cfg)
    T.final_eval(cfg, tta=True)
PY
```

For the reference comparison, `tip_analysis.esdnet_reference` obtains the published [CVMI-Lab/UHDM](https://github.com/CVMI-Lab/UHDM) code and TIP weights when missing. The repository is Apache-2.0. The full shard dataset and network access are required for this operation. The original test manifest and E4 split summary are in `reference_manifests/tip2018/`. Run in a configured environment:

```bash
PYTHONPATH=python python - <<'PY'
import m3_tip as T
from tip_analysis import esdnet_reference
cfg = T.Config(data_root='/path/to/p256', local_cache='/path/to/cache')
esdnet_reference(cfg, ref_dir='outputs/esdnet_reference', repo='outputs/UHDM')
PY
```

Other analysis scripts include `python/tip_analysis.py` (spectral bands and failure analysis), `python/tip_panels.py` (visual panels), `python/tip_classical.py` (classical results) and `python/tip_efficiency.py`. For example:

```bash
python python/tip_efficiency.py --out outputs/efficiency_recheck.json
```

## FHDMi calibration

The original 249 training and 61 validation pair identities, scene information, hashes and patch mappings are in `data/real_full/`. These are 1920×1080 RGB PNG restoration pairs; the original official split membership of the local extract was unverified. Request the full frames via the [official FHDMi project](https://github.com/PKU-IMRE/FHDe2Net). Follow the dataset authors' access and usage conditions. The frozen MSF_CRMD and tone curve coefficients are available in `outputs/msf_crmd/` and in the parent checkpoint folder. The calibration and evaluation code is in `python/classical/` and `matlab/classical/`. Some calibration stages require the original source frames. The original tone-curve normal-equation cache and selection results are also included. The source paths in older diagnostic scripts may need to be set to the local dataset location. The saved calibration summaries are in `../results/classical/`.

## Verification scope

The earlier experiment files are included for traceability. Full historical runs require the indicated original data and intermediate model files, and were not repeated during the submission review. The final reference results and current runnable application are documented in the parent README. The dataset source links are provided for research use under their respective terms.
