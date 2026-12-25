"""Phase 2 on Synthetic V3 validation. See outputs/hybrid_optimization/phase2/."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from dataset import validate_source_splits
from device import get_device
from evaluate import BASELINES, OUTPUT, load_model
from optimize_hybrid import LOSS_GRID, Study, read_json

PHASE = OUTPUT / "phase2"
INDEX = OUTPUT / "experiment_summary.csv"
ABLATIONS = (
    ("A0", "control", (), None),
    ("A1", "without_residual_guidance", ("--no-residual-guidance",), None),
    ("A2", "without_adaptive_gate", ("--no-adaptive-gate",), None),
    ("A3", "without_dilation", ("--no-dilation",), None),
    ("A4", "without_learned_fusion", ("--no-learned-fusion",), None),
    ("A5", "without_correction_regularization", (), 4),
    ("A6", "without_log_mse", (), 2),
    ("A7", "without_preservation", (), 3),
)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def records():
    return pd.read_csv(INDEX).query("status == 'measured'")


def existing(experiment):
    return records().query("experiment == @experiment").iloc[-1]


def model_paths():
    return {
        "M1": BASELINES["M1 Final"], "M2": BASELINES["M2 Final"],
        "M3 V1 Last": BASELINES["M3 V1 Last"], "M3 V2 Original": BASELINES["M3 V2 Best Trained"],
        "M3 V2 Optimized": Path(existing("extended").checkpoint),
        "M3 V2 Joint": Path(existing("joint_pilot").checkpoint),
        "M3 V3 Pilot": Path(existing("confidence_gate").checkpoint),
    }


def verify_references():
    root = OUTPUT.parents[1]
    manifest = (OUTPUT / "audit/reference_sha256.txt").read_text().splitlines()
    assert len(manifest) == 79
    for line in manifest:
        expected, relative = line.split("  ", 1)
        if digest(root / relative) != expected:
            raise ValueError(f"Reference changed: {relative}")
    return len(manifest)


def audit():
    PHASE.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(INDEX)
    interrupted = frame.experiment.eq("without_residual_guidance") & frame.status.eq("failed")
    for row in frame.loc[interrupted].itertuples():
        if "KeyboardInterrupt" not in (Path(row.run) / "training.log").read_text():
            raise ValueError(f"Interruption not confirmed for {row.run}")
    if interrupted.any():
        frame.loc[interrupted, "status"] = "interrupted"
        tmp = INDEX.with_suffix(".tmp")
        frame.to_csv(tmp, index=False)
        tmp.replace(INDEX)
    checkpoints = []
    paths = {*model_paths().values(), *(Path(path) for path in frame.query("status == 'measured'").checkpoint)}
    for path in sorted(paths):
        model, epoch = load_model(path, torch.device("cpu"))
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        disk = read_json(path.parents[1] / "config.json")
        if checkpoint["config"] != disk:
            raise ValueError(f"Checkpoint configuration mismatch: {path}")
        checkpoints.append({"path": str(path), "epoch": epoch, "sha256": digest(path),
                            "parameters": sum(p.numel() for p in model.parameters())})
    (PHASE / "verification.json").write_text(json.dumps({
        "references_matched": verify_references(), "split": validate_source_splits(),
        "checkpoints": checkpoints, "experiment_status": frame.status.value_counts().to_dict(),
    }, indent=2) + "\n")


def ablate(device):
    study = Study(str(device), resume=True)
    for _, label, flags, index in ABLATIONS:
        weights = tuple(0.0 if i == index else weight for i, weight in enumerate(LOSS_GRID["E4"]))
        study.run("architecture_ablation", label, weights, epochs=2, extra=flags)


def ablation_summary(device, output):
    from phase2_validation import save_plot, write_report
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for code, label, _, _ in ABLATIONS:
        experiment = existing(label)
        run = Path(experiment.run)
        summary = read_json(run / "results/training_summary.json")
        best = summary["best_trained_metrics"]
        history = pd.read_csv(run / "results/training_history.csv")
        selected = history[history.epoch == best["epoch"]].iloc[0]
        rows.append({
            "code": code, "experiment": label, "epochs": int(experiment.epochs), "best_epoch": best["epoch"],
            "psnr": best["output_psnr"], "ssim": best["output_ssim"], "mae": best["mae"],
            "mse": best["output_mse"], "m2_gain_db": best["output_psnr"] - experiment.initial_psnr,
            "m2_degradation_pct": best["m2_degradation_pct"],
            "parameters": summary["parameters"], "trainable_parameters": summary["trainable_parameters"],
            "training_seconds": experiment.runtime_seconds, "mean_correction": best["mean_correction"],
            "gate_mean": best.get("gate_mean", selected.get("gate_mean")),
            "gate_std": best.get("gate_std", selected.get("gate_std")),
            "gate_saturation": best.get("gate_saturation", selected.get("gate_saturation")),
            "checkpoint": experiment.checkpoint,
        })
    frame = pd.DataFrame(rows)
    control = frame.iloc[0]
    frame["psnr_vs_a0_db"] = frame.psnr - control.psnr
    frame["degradation_vs_a0_points"] = frame.m2_degradation_pct - control.m2_degradation_pct
    frame.to_csv(output / "architecture_ablation_summary.csv", index=False)
    shortlist = frame.iloc[1:5].copy()
    shortlist = shortlist[(shortlist.psnr_vs_a0_db.abs() >= .05) |
                          (shortlist.degradation_vs_a0_points.abs() >= 5.0)]
    shortlist = shortlist.assign(priority=shortlist.psnr_vs_a0_db.abs()).nlargest(2, "priority")
    follow_up = []
    for candidate in shortlist.itertuples():
        _, label, flags, _ = next(item for item in ABLATIONS if item[0] == candidate.code)
        study = Study(str(device), resume=True)
        follow_up.append(study.run("architecture_ablation_followup", label, LOSS_GRID["E4"],
                                   epochs=5, extra=flags))
    if follow_up:
        pd.DataFrame([existing("E4").to_dict(), *follow_up]).to_csv(
            output / "five_epoch_followup.csv", index=False
        )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(frame.code, frame.psnr_vs_a0_db)
    axes[0].set_ylabel("PSNR change from A0 (dB)")
    axes[1].bar(frame.code, frame.m2_degradation_pct)
    axes[1].set_ylabel("Degraded vs M2 (%)")
    save_plot(figure, output / "architecture_ablation_comparison.png")
    joint = existing("joint_pilot")
    write_report(output / "architecture_ablation_report.md", "M3 V2 mimari ve loss ablasyonu", [
        "Her A0–A7 koşusu M2 başlangıcı, seed 42, batch 2, LR 1e-4, aynı veri ve iki epoch kullanır. Bir seferde bir bileşen kapatıldı. A0 arşivden alındı. Eski A1 ilk epoch'u kesildiği için ayrı iki epoch'luk kayıt kullanıldı. Beş epoch'luk eski loss deneylerinin bütçesi veya ağırlıkları farklıydı.",
        "Gate kapalıyken sigmoid(-1) sabiti kullanıldı ve max correction 0,1 olarak bırakıldı. Böylece baştaki efektif düzeltme ölçeği aynı. Öğrenilmiş gate zamanla değiştiği için tablo gerçekleşen gate ve correction istatistiklerini ayrı verir. Dilation kapalıyken üç konvolüsyon dilation 1 kullandı. Fusion yerine üç kolun ortalaması alındı. Kullanılmayan gate ve fusion ağırlıkları checkpoint biçimini korumak için modelde kaldı, fakat trainable parametre sayısı azaldı.",
        *[f"{row.code} {row.experiment} {row.psnr:.5f} dB, A0 farkı {row.psnr_vs_a0_db:+.5f} dB, M2 bozulma %{row.m2_degradation_pct:.2f}. Parametre {row.parameters} toplam ve {row.trainable_parameters} eğitilebilir." for row in frame.itertuples()],
        f"Beş epoch takip eşiği A1–A4 için |PSNR farkı| ≥ 0,05 dB veya |bozulma farkı| ≥ 5 yüzde puandı. Takibe alınan aday sayısı {len(follow_up)}. İki epoch sonuçları erken eğitim davranışını gösterir.",
        f"Mevcut joint pilot {joint.psnr:.4f} dB ve %{joint.degradation_pct:.2f} bozulma verdi. Başlangıçta eğitilmiş bir spatial dal ve ayrı Fourier/spatial learning rate kullanıldığı için A0–A7 ile aynı kontrollü mimari ablasyona dahil edilmedi.",
    ])
    return frame


def p0(device):
    from phase2_benchmarks import clean_preservation, fft_benchmark, runtime_benchmark
    from phase2_validation import load_csv, run_validation

    ablate(device)
    ablation_summary(device, PHASE / "ablation")
    paths = model_paths()
    validation_dir = PHASE / "validation"
    if (validation_dir / "statistical_analysis.md").exists():
        validation = load_csv(validation_dir / "final_per_image_metrics.csv")
    else:
        validation = run_validation(paths, device, validation_dir)
    clean_dir = PHASE / "clean"
    if not (clean_dir / "clean_preservation_report.md").exists():
        clean_preservation(paths, device, clean_dir)
    runtime_dir = PHASE / "runtime"
    if not (runtime_dir / "runtime_report.md").exists():
        runtime_benchmark(paths, device, runtime_dir, validation)
    fft_dir = PHASE / "fft"
    if not (fft_dir / "fft_benchmark_report.md").exists():
        fft_benchmark(device, fft_dir)


def p1(device):
    from phase2_benchmarks import clean_preservation
    from phase2_optimization import gamma_sweep, needs_identity_trial, seed_study
    from phase2_validation import OPT, cached_baseline, write_report
    from evaluate import evaluate

    seed_study(device, PHASE / "seeds", extensions=True)
    paths = model_paths()
    folder = PHASE / "optimization"
    scaling = folder / "correction_scaling_summary.csv"
    if not scaling.exists():
        gamma_sweep(paths, device, folder)
    clean = pd.read_csv(PHASE / "clean/clean_preservation_per_image.csv")
    triggered = needs_identity_trial(clean)
    paragraphs = [
        "Identity eğitimi eşiği ortalama MAE +0,001 ve 10 kaynağın en az 7'sinde artış veya SSIM −0,005 ve en az 7 kaynakta düşüş olarak belirlendi.",
        "Global ölçekler eğitimden önce mevcut frozen checkpoint üzerinde ölçüldü.",
    ]
    if triggered:
        study = Study(str(device), resume=True)
        candidates = {}
        for weight in (.05, .10):
            label = f"identity_{weight:g}"
            trial = study.run("phase2_identity", label, LOSS_GRID["E4"], epochs=5,
                              extra=("--identity-weight", str(weight)))
            candidates[f"M3 V2 {label}"] = Path(trial["checkpoint"])
        clean_preservation({"M2": paths["M2"], OPT: paths[OPT], **candidates}, device,
                           folder / "identity_clean", panels=False)
        reference = cached_baseline().query("model == 'M2 Final'")
        evaluated = folder / "identity_validation"
        if not (evaluated / "evaluation.json").exists():
            evaluate(candidates, evaluated, device, reference=reference)
        paragraphs.append("Temiz görüntü koruması eşiği karşılandı. İki 5 epoch identity pilotu ve koruma karşılaştırması kaydedildi.")
    else:
        paragraphs.append("M2 ile karşılaştırıldığında temiz görüntü koruması eşiği aşılmadı. Yeni identity ağırlığı eğitimi gerekmedi.")
    paragraphs.append("Joint ve V3 çıktıları bu aşamada referans olarak korundu. Loss veya mimari için ek tarama yapılmadı.")
    write_report(folder / "optimization_decision.md", "Sınırlı optimizasyon kararı", paragraphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "ablate", "p0", "p1", "final"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.stage == "audit":
        audit()
    elif args.stage == "ablate":
        ablate(get_device(args.device))
    elif args.stage == "p0":
        p0(get_device(args.device))
    elif args.stage == "p1":
        p1(get_device(args.device))
    elif args.stage == "final":
        from phase2_finalization import finalize
        finalize(get_device(args.device))


if __name__ == "__main__":
    main()
