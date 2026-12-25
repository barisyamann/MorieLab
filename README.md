# MoireLab

**Adaptive Moiré Removal Using Custom-Developed Fourier Transform Algorithms and Learnable Frequency-Domain Filters**

CENG471 Introduction to Image Processing, term project, 2026–2027 Fall Semester.

## Submission files

- Report ([PDF](22118080082_Barış_Yaman_report.pdf))
- Presentation ([PowerPoint](22118080082_Barış_Yaman_presentation.pptx) · [PDF](22118080082_Barış_Yaman_presentation.pdf))

## Aim of the project

When you photograph a screen, interference between the screen's pixel grid and the camera's sensor grid produces coloured wavy patterns (moiré). This project compares three restoration methods on TIP2018 with the same metric code. The CNN and hybrid are measured on all 11,851 test images and the classical method on every tenth image (1,186). Our custom Fourier transforms are used in the classical and hybrid restoration paths. The CNN is a spatial-domain baseline.

## Running

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To try the three methods on the same image:

```bash
python main.py
```

This runs the classical method, the CNN and the hybrid model on a TIP2018 test image included in the package. It prints a PSNR/SSIM table and saves a comparison figure to the `outputs/` folder. The second row of the figure shows the stages of the hybrid model: spectrum, learned mask, tone correction and output. A CPU is enough.

```bash
python main.py --list                      # the 24 samples in the package
python main.py --sample image_test_part003_00003122
python main.py --image my_screen_photo.jpg
python main.py --tta                       # CNN/hybrid averaged over 4 flips (the reported setting, demo scores in the slides)
python main.py --all --tta                 # table of means over all 24 samples
python main.py --method hybrid             # one method only: classical | cnn | hybrid
```

Live demo interface and tests:

```bash
python app.py        # http://127.0.0.1:7860 in the browser (on macOS you can also double-click Start_Demo.command)
pytest               # Python tests
```

The web demo defaults to the live-demo slide sample and four-flip TTA, matching the reported comparison. The stage panels show a single forward pass. Included classical sample outputs are precomputed in MATLAB; run the MATLAB demo below for live classical processing.

The classical method is in MATLAB. From the project root:

```matlab
main('demo')         % our own FFT and MSF_CRMD step by step: spectra, two modes, PSNR/SSIM
main('tests')        % DFT / FFT / 2-D FFT and MSF_CRMD tests
```

MATLAB R2023b or later is enough; no extra toolboxes are needed. Development used R2026b. Without MATLAB the Python side still works: the classical results for the samples ship with the package.

## File layout

```text
MoireLab/
├── README.md        # Project overview and run instructions
├── 22118080082_Barış_Yaman_report.pdf
├── 22118080082_Barış_Yaman_presentation.{pdf,pptx}
├── main.py          # Terminal demo: the three methods on the same image
├── app.py           # Live demo interface (in the browser)
├── main.m, setup.m  # MATLAB entry point (classical method)
├── src/
│   ├── classical/   # Method 1 (MATLAB): fourier/ our own DFT and FFT, msf_crmd/, metrics/
│   ├── cnn/         # Method 2: model.py (ToneHead + TextureNet)
│   ├── hybrid/      # Method 3: custom_fft.py, learnable_fourier.py, model.py
│   ├── data.py      # TIP2018 data
│   ├── training.py  # Training (settings, losses, training loop)
│   ├── evaluation.py# Metrics (PSNR, SSIM, band metric, edge metrics)
│   └── inference.py # Model loading and running on a single image
├── scripts/         # Data preparation, training and evaluation
├── checkpoints/     # Trained models
├── data/            # Sample data
├── results/         # Reported experiment results
├── tests/           # Automated tests (Python and MATLAB)
└── reproduction/    # Original development code, earlier experimental inputs and records
```

You can start following the code from `main.py`. All three methods are called from there: the classical method via `src/inference.py: run_classical`, the CNN via `src/cnn/model.py: MoireCNN`, the hybrid via `src/hybrid/model.py: HybridFourierCNN`.

## Algorithms

| # | Method | Source code |
|---|---|---|
| 1 | **Classical Fourier method (MSF_CRMD)**: in YCbCr space, on overlapping 512×512 Hann windows, Wiener-type spectral moiré suppression with our own FFT (mainly in the colour channels), followed by optional global brightness and vignetting correction. Coefficients were fitted on FHDMi | [msf_crmd_restore.m](src/classical/msf_crmd/msf_crmd_restore.m), [custom_fft2.m](src/classical/fourier/custom_fft2.m) |
| 2 | **CNN (M3)**: global tone correction from a downscaled image (colour matrix, tone curve, vignetting grid) and a U-Net that fixes moiré and texture | [model.py](src/cnn/model.py) |
| 3 | **Hybrid Fourier-CNN**: a learnable Fourier filter in front of the CNN that predicts an image-specific frequency mask, using our own differentiable FFT | [model.py](src/hybrid/model.py), [learnable_fourier.py](src/hybrid/learnable_fourier.py), [custom_fft.py](src/hybrid/custom_fft.py) |

Our own Fourier transforms:
- **MATLAB:** DFT/IDFT (matrix product) and radix-2 FFT/IFFT. The FFT has four versions (recursive, iterative, vectorised and cached); the 2-D FFT is built from separable 1-D transforms.
- **PyTorch:** a differentiable radix-2 FFT that keeps the real and imaginary parts in separate tensors. The custom restoration transform uses its own butterfly operations. Library FFTs are used as verification references and for the diagnostic band metric and QC phase correlation.

## Main results

Official TIP2018 test set, 11,851 images (256×256, ESDNet protocol). All numbers are in [results/summary.json](results/summary.json).

| Method | Parameters | PSNR (dB) | Gain | SSIM |
|---|---:|---:|---:|---:|
| Input (no processing) | – | 19.65 | – | – |
| Classical MSF_CRMD, Fourier + colour* | – | 20.94 | +1.29 | 0.749 |
| CNN M3 (E1) | 2.79M | 27.70 | +8.05 | 0.867 |
| **Hybrid Fourier-CNN (E4, final)** | 7.62M | **29.47** | **+9.82** | **0.883** |
| ESDNet (literature, published weights) | 5.93M | 29.81 | +10.16 | 0.881 |
| ESDNet-L (literature, published weights) | 10.62M | 30.11 | +10.46 | 0.885 |

\*The classical method was measured on every 10th image of the test set (1,186 images). The deep models use the mean over 4 flips (TTA).

- The final hybrid model is 0.34 dB behind ESDNet; its SSIM is slightly higher than ESDNet's.
- Bypassing the trained E4 Fourier mask changes PSNR by about 0.000013 dB without TTA. E4 also has a larger network and longer training, so a matched training experiment is needed to isolate their effects. The radial average of spectral energy over 64 test images is lower for the input than the target. Individual photos can still contain local moiré peaks, and an attenuation-only mask cannot recover lost spectral energy (section 6.10).
- The classical method improves PSNR modestly. About 79.4% of the measured input error energy is in the low-frequency band. The higher band includes moiré, texture and alignment errors.

## Training and experiment commands

Training ran in Google Colab on an NVIDIA A100. The prepared TIP2018 data is about 53 GB.

```bash
python scripts/prepare_tip2018.py --split train --root /path/to/extracted/train --out /path/to/p256
python scripts/prepare_tip2018.py --split test --root /path/to/extracted/test --out /path/to/p256
python scripts/train.py --exp cnn_e1        --data <data> --out runs/cnn_e1
python scripts/train.py --exp hybrid_stage1 --data <data> --out runs/hybrid_stage1
python scripts/train.py --exp hybrid_e4     --data <data> --out runs/hybrid_e4 --init runs/hybrid_stage1/best_ema.pt
python scripts/evaluate.py model --ckpt checkpoints/hybrid_e4.pt --data <data> --out results/hybrid_e4
```

- **Stages:** The hybrid model was trained in two stages. The report calls stage 1 E2b: 150k steps were planned and the Colab session ended at step 20k. Stage 2 (E4) ran 100k more steps from those weights.
- **Settings:** All settings are in `src/training.py: EXPERIMENTS`.
- **Interruptions:** If the connection drops, the same command resumes where it stopped.
- **Classical method:** use the reported sorted every-tenth-image subset in a fresh output directory. Run `python scripts/evaluate.py export --data <data> --png tip_test_png_sub10 --stride 10`, then in MATLAB run `main('tip2018', 'tip_test_png_sub10', 'outputs/classical')`, and score with `python scripts/evaluate.py classical --data <data> --results outputs/classical --mode full_dc --subset tip_test_png_sub10`. The edge evaluation uses this same subset.

Files in `checkpoints/`:
- `cnn_e1.pt` (step 58,000) and `hybrid_e4.pt` (step 100,000): weights of the reported models.
- `classical/`: parameters of the classical method, fitted on FHDMi.

## Data

- **`data/tip2018_sample/`**: 24 pairs from the TIP2018 test set. It holds the shard format used in training (`test/`), PNGs of the same pairs (`png/`) and the MATLAB outputs of the classical method (`classical/`).
- **`data/fhdmi_sample/`**: two FHDMi frames, used only by the MSF_CRMD tests.

For TIP2018, extract the original source/ and target/ folders for each split before running the preparation commands. The prepared training shards have a 264×264 stored size and produce random 256×256 crops. The test shards are 256×256.

Dataset access and usage:
- [TIP2018 raw archives (Hugging Face mirror)](https://huggingface.co/datasets/zxbsmk/TIP-2018), Sun et al. (2018). Follow original authors’ and underlying ImageNet image usage terms.
- [FHDMi official project and download instructions](https://github.com/PKU-IMRE/FHDe2Net), He et al. (2020). The full local subset is documented by hashes and split manifests under `reproduction/data/real_full/`. Consult the original dataset access and usage terms.
- [BSDS500 official resource page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html), Arbeláez et al. (2011). Source selections and generator are in `reproduction/`; use for academic research and follow Berkeley’s terms.

## Earlier experiments and reproducibility

The original development code for V1–V6, the synthetic generator, E2a/E3, reference ESDNet evaluation, failure analysis, figure panels, and efficiency is included in [reproduction/](reproduction/README.md). The historical source snapshot is identified by its original Git commit in that README. It also contains the exact frozen synthetic-test weights, dataset manifests, and original per-image synthetic evaluation records. The full TIP2018/FHDMi archives and intermediate TIP2018 training checkpoints require separate access or retraining. The main demo uses the compact source tree above.

The delivery repository is [barisyamann/MorieLab](https://github.com/barisyamann/MorieLab). The files in this package identify the delivered version; the historical snapshot is included locally.

## Verification (on this package, 23.12.2026)

| Check | Result |
|---|---|
| `pytest` | 41 passed, 2 MPS tests skipped in the review environment. Coverage: our FFT = `torch.fft`, learnable filter (Hermitian symmetry, DC protection, gradients), parameter counts match the report, the trained models remove moiré on the samples and hybrid > CNN, training / resume / warm start / test evaluation on fake mini data, the interface |
| `main('tests')` (MATLAB) | Previously recorded: 42 FFT tests + 9 MSF_CRMD tests passed. Review environment: MATLAB could not start due to a Qt/NEON error. |
| Models | The simplified code loads both checkpoints; outputs are pixel-identical to the development repository code (difference 0) |
| Metric code | On the 24 samples, PSNR, SSIM, TTA, band metric and classical scoring give the same results as the development repository code |
| Classical method | The output of `main('demo')` is pixel-identical to the precomputed MATLAB result in the package |
| `python main.py --all --tta` (24 samples) | input 19.73 → classical 20.86 → CNN 27.98 → hybrid 29.85 dB |
