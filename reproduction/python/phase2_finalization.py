"""Validate phase-2 artifacts and write the frozen Synthetic V3 profiles."""
import json
import shutil
from pathlib import Path

import pandas as pd
import torch

from dataset import validate_source_splits
from phase2 import INDEX, PHASE, digest, model_paths, verify_references
from phase2_benchmarks import clean_preservation, interleaved_batch_one, runtime_benchmark
from phase2_validation import OPT, cached_baseline, group_metrics, load_csv, source_bootstrap, write_report
from evaluate import evaluate


def plain(value):
    return json.loads(pd.Series(value, dtype=object).to_json())


def freeze_profile(path, name, score, clean, runtime, gamma):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    architecture = {key: config[key] for key in (
        "in_channels", "frequency_features", "frequency_initial_bias", "protect_dc_component",
        "v2_spatial_features", "v2_spatial_blocks", "freeze_fourier", "max_correction",
        "residual_guidance", "adaptive_gate", "dilation", "learned_fusion",
    ) if key in config}
    architecture["global_correction_gamma"] = gamma
    history = pd.read_csv(path.parents[1] / "results/training_history.csv")
    selected_epoch = history.loc[history.epoch.eq(checkpoint["epoch"])].iloc[0]
    learning_rate = selected_epoch.get("learning_rate", config["learning_rate"])
    if pd.isna(learning_rate):
        learning_rate = config["learning_rate"]
    weights = ("pixel_weight", "frequency_weight", "identity_weight", "mse_weight", "log_mse_weight",
               "preservation_weight", "correction_weight")
    losses = {key: config.get(key, 0.0) for key in weights}
    if checkpoint["model_name"] == "m2":
        losses = {key: losses[key] for key in ("pixel_weight", "frequency_weight", "identity_weight")}
    return {
        "model_name": checkpoint["model_name"], "label": name,
        "checkpoint_path": str(path.relative_to(PHASE.parents[2])),
        "checkpoint_sha256": digest(path), "architecture": architecture, "seed": config["seed"],
        "learning_rate": float(learning_rate),
        "loss_weights": losses, "best_epoch": checkpoint["epoch"],
        "validation_split": "validation", "dataset": "synthetic_v3",
        "validation_psnr": float(score["mean_psnr"]), "validation_ssim": float(score["ssim"]),
        "degradation_rate": float(score["degradation_rate"]),
        "parameter_count": int(runtime.iloc[0].parameters),
        "runtime": [
            {"batch_size": int(row.batch_size), "device": row.device, "median_ms": row.median_ms,
             "mean_ms": row.mean_ms, "p95_ms": row.p95_ms, "throughput_images_per_s": row.throughput_images_per_s}
            for row in runtime.itertuples()
        ],
        "clean_image_metrics": plain(clean.to_dict()),
        "test_evaluation_performed": False,
    }


def recheck():
    verified = json.loads((PHASE / "verification.json").read_text())
    for entry in verified["checkpoints"]:
        if digest(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Earlier checkpoint changed: {entry['path']}")
    return {
        "reference_files_matched": verify_references(),
        "earlier_checkpoint_hashes_matched": len(verified["checkpoints"]),
        "dataset_splits": validate_source_splits(),
    }



def quality_seed(seeds):
    """Screen 20-epoch results for score, stability, and clean preservation."""
    complete = seeds[seeds.epoch_budget == 20]
    original = complete[complete.seed == 42].iloc[0]
    candidates = complete[
        (complete.psnr >= original.psnr - 0.02)
        & (complete.ssim >= original.ssim - 0.001)
        & (complete.degradation_pct <= original.degradation_pct - 1)
        & (complete.clean_mae <= original.clean_mae + 0.0002)
    ]
    if candidates.empty:
        return original
    return candidates.sort_values(["degradation_pct", "psnr", "ssim"], ascending=[True, False, False]).iloc[0]

def finalize(device):
    output = PHASE / "final"
    output.mkdir(parents=True, exist_ok=True)
    for required in (
        "validation/statistical_analysis.md", "validation/remaining_failure_report.md",
        "ablation/architecture_ablation_report.md", "fft/fft_benchmark_report.md",
        "runtime/runtime_report.md", "clean/clean_preservation_report.md", "seeds/reproducibility_report.md",
        "optimization/optimization_decision.md", "final_pytest.txt",
    ):
        if not (PHASE / required).is_file():
            raise FileNotFoundError(f"Missing completed Phase 2 artifact: {required}")
    verification = recheck()
    (output / "repository_verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    paths = model_paths()
    frame = load_csv(PHASE / "validation/final_per_image_metrics.csv")
    comparison = group_metrics(frame, ["model"]).set_index("model")
    runtime = pd.read_csv(PHASE / "runtime/runtime_benchmark.csv")
    source = pd.read_csv(PHASE / "validation/source_level_comparison.csv")
    intervals = pd.read_csv(PHASE / "validation/bootstrap_confidence_intervals.csv").set_index("metric")
    seeds = pd.read_csv(PHASE / "seeds/seed_experiments.csv")
    seed_stats = pd.read_csv(PHASE / "seeds/seed_aggregate_statistics.csv").set_index("epoch_budget")
    clean = pd.read_csv(PHASE / "clean/clean_preservation_summary.csv").set_index("model")
    scale = pd.read_csv(PHASE / "optimization/correction_scaling_summary.csv").sort_values(
        ["psnr", "degradation_rate", "ssim"], ascending=[False, True, False]
    ).iloc[0]
    gamma = float(scale.gamma)
    chosen_seed = quality_seed(seeds)
    hybrid_path = paths[OPT]
    score = comparison.loc[OPT].copy()
    clean_score = clean.loc[OPT]
    hybrid_runtime = runtime[runtime.model == OPT]
    selected_ci = intervals.loc["psnr_gain_db"].to_dict()
    if chosen_seed.seed != 42:
        hybrid_path = Path(chosen_seed.checkpoint)
        gamma = 1.0
        selected_validation = output / "selected_candidate_validation"
        if not (selected_validation / "evaluation.json").exists():
            evaluate({OPT: hybrid_path}, selected_validation, device,
                     reference=cached_baseline().query("model == 'M2 Final'"))
        scored = load_csv(selected_validation / "per_image_metrics.csv")
        score = group_metrics(scored, ["model"]).set_index("model").loc[OPT]
        comparison.loc[f"M3 V2 Selected (seed {int(chosen_seed.seed)})"] = score
        clean_label = f"Seed {int(chosen_seed.seed)}, budget 20"
        clean_score = pd.read_csv(PHASE / "seeds/clean/clean_preservation_summary.csv").set_index("model").loc[clean_label]
        selected_source = scored.groupby("source_id", as_index=False).agg(
            psnr_gain_db=("hybrid_gain_over_m2", "mean"),
            ssim_gain=("hybrid_ssim_gain_over_m2", "mean"),
            degradation_rate=("m2_degraded", "mean"),
        )
        selected_source.to_csv(selected_validation / "source_level_comparison.csv", index=False)
        selected_ci = source_bootstrap(selected_source.psnr_gain_db.to_numpy())
        pd.DataFrame([{"metric": "psnr_gain_db", **selected_ci},
                      {"metric": "ssim_gain", **source_bootstrap(selected_source.ssim_gain.to_numpy())}]).to_csv(
            selected_validation / "bootstrap_confidence_intervals.csv", index=False
        )
        selected_benchmark = output / "selected_candidate_runtime"
        measured = selected_benchmark / "runtime_benchmark.csv"
        hybrid_runtime = (pd.read_csv(measured) if measured.exists() else
                          runtime_benchmark({OPT: hybrid_path}, device, selected_benchmark, scored))
    elif gamma != 1.0:
        _, scaled = clean_preservation({OPT: hybrid_path}, device, output / "scaled_clean", gamma=gamma, panels=False)
        clean_score = scaled.loc[OPT]
        score["mean_psnr"], score["ssim"], score["degradation_rate"] = scale.psnr, scale.ssim, scale.degradation_rate
    baseline = freeze_profile(paths["M2"], "M2", comparison.loc["M2"], clean.loc["M2"],
                              runtime[runtime.model == "M2"], None)
    hybrid = freeze_profile(hybrid_path, OPT, score, clean_score, hybrid_runtime, gamma)
    if gamma != 1.0:
        hybrid["runtime_scope"] = "Unscaled frozen checkpoint except for the interleaved batch-1 check."
    retest_file = PHASE / "runtime/interleaved_batch1_check.csv"
    retest = (pd.read_csv(retest_file).set_index("model") if retest_file.exists()
              else interleaved_batch_one({**paths, OPT: hybrid_path}, device, PHASE / "runtime", gamma))
    baseline["runtime_interleaved_batch1"] = plain(retest.loc["M2"].to_dict())
    hybrid["runtime_interleaved_batch1"] = plain(retest.loc[OPT].to_dict())
    hybrid["source_psnr_bootstrap"] = plain(selected_ci)
    complete = seeds[seeds.epoch_budget == 20]
    gain_low, gain_high = intervals.loc["psnr_gain_db", ["ci_2_5", "ci_97_5"]]
    gain = hybrid["validation_psnr"] - baseline["validation_psnr"]
    ratio = retest.loc[OPT, "median_ms"] / retest.loc["M2", "median_ms"]
    primary = baseline
    selection = {
        **primary, "default_profile": "lightweight", "quality_alternative": "selected_hybrid_model.json",
        "selection_basis": "Small validation gain relative to inference cost and only 10 reused validation sources.",
    }
    for name, values in (("selected_model", selection), ("selected_lightweight_model", baseline),
                         ("selected_hybrid_model", hybrid)):
        (output / f"{name}.json").write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    comparison.reset_index().to_csv(output / "final_model_comparison.csv", index=False)
    shutil.copyfile(INDEX, output / "final_experiment_summary.csv")
    shutil.copyfile(PHASE / "final_pytest.txt", output / "unit_test_summary.txt")
    write_report(output / "final_model_selection_report.md", "Synthetic V3 model seçimi", [
        f"**Varsayılan ve hafif profil M2.** {baseline['validation_psnr']:.4f} dB PSNR, {baseline['validation_ssim']:.5f} SSIM ve {baseline['parameter_count']:,} parametre. Batch 1 medyanı {baseline['runtime'][0]['median_ms']:.3f} ms.",
        f"**Kalite odaklı profil frozen M3 V2, seed {hybrid['seed']}, epoch {hybrid['best_epoch']}, gamma {gamma:g}.** {hybrid['validation_psnr']:.4f} dB ve {hybrid['validation_ssim']:.5f} SSIM. {hybrid['parameter_count']:,} parametre ve batch 1 checkpoint medyanı {hybrid['runtime'][0]['median_ms']:.3f} ms. M2'ye göre bozulma %{100*hybrid['degradation_rate']:.2f}.",
        f"Kalite profilinin ortalama PSNR kazanımı {gain:+.4f} dB, dönüşümlü batch 1 çıkarım maliyeti {ratio:.2f}×. Seçilen checkpoint'in gamma 1 için 10 kaynaklı %95 GA [{selected_ci['ci_2_5']:+.4f}, {selected_ci['ci_97_5']:+.4f}] dB. 20 epoch bütçesinde {len(complete)} seed, ortalama PSNR {complete.psnr.mean():.4f} dB.",
        f"Temiz kaynak MAE'si M2'de {baseline['clean_image_metrics']['mae']:.7f}, seçilen hibritte {hybrid['clean_image_metrics']['mae']:.7f}. Varsayılan profil sınırlı validation kapsamı ve gecikme maliyetini gözetir. Seçim kuralı seed 42'ye göre PSNR'de en fazla 0,02 dB, SSIM'de en fazla 0,001 ve temiz MAE'de en fazla +0,0002 tavizle en az 1 yüzde puan bozulma azalmasını aradı. Eşiği geçenler bozulma, PSNR ve SSIM sırasıyla karşılaştırıldı.",
        f"İlk ölçümde V2'nin batch 1 süreleri daha değişken olduğu için M2, seçilen V2 ve V3 aynı görüntüde dönüşümlü ölçüldü. Medyanlar M2 {retest.loc['M2', 'median_ms']:.3f} ms, V2 {retest.loc[OPT, 'median_ms']:.3f} ms, V3 {retest.loc['M3 V3 Pilot', 'median_ms']:.3f} ms. [Dönüşümlü kontrol](../runtime/interleaved_batch1_check.csv).",
        "Checkpoint SHA-256 değerleri, eğitim seed'leri, loss ve üretim ayarları JSON dosyalarında donduruldu.",
    ])
    fft = pd.read_csv(PHASE / "fft/fft_accuracy.csv")
    gradients = pd.read_csv(PHASE / "fft/fft_gradient_accuracy.csv")
    ablation = pd.read_csv(PHASE / "ablation/architecture_ablation_summary.csv")
    failures = pd.read_csv(PHASE / "validation/remaining_failure_cases.csv")
    native = fft.query("implementation == 'pytorch' and device == 'mps'")
    custom = fft.query("implementation == 'custom' and status == 'measured'")
    gradient_error = gradients.query("implementation == 'custom' and status == 'measured'").relative_l2_error.max()
    gates = pd.read_csv(PHASE / "validation/gate_residual_analysis.csv")
    gate = gates[gates.model == OPT]
    write_report(output / "final_hybrid_report.md", "MoireLab Phase 2 final validation raporu", [
        f"**M2 varsayılan model, frozen M3 V2 kalite profili.** Seçim Synthetic V3 validation ile donduruldu. Kalite profili {gain:+.4f} dB kazanç ve {ratio:.2f}× batch 1 checkpoint gecikmesi verdi. [Model seçimi](final_model_selection_report.md).",
        "İlk M3 V2 iyi Fourier restorasyonlarını sıkça bozuyordu. M2'nin en iyi 60 örneğinin 51'i geriledi. Log-MSE ve M2 preservation ile uzun frozen model 36,1469 dB ve %4,58 bozulmaya ulaştı. Joint pilot PSNR'yi 36,1100 dB'ye düşürdü. V3 eş epoch bütçesinde V2'nin skorunu aşmadı. [İlk hata analizi](../../failure_analysis/analysis_report.md).",
        f"A0–A7 aynı iki epoch bütçesiyle karşılaştırıldı. En büyük mutlak A0 farkı {ablation.psnr_vs_a0_db.abs().max():.4f} dB. Joint pilot, ayrı başlangıç ve LR nedeniyle eş kontrollü karşılaştırma sayılmadı. [Ablasyon](../ablation/architecture_ablation_report.md).",
        f"Aynı bütçedeki seed grupları ayrı raporlandı. 5 epoch ortalaması {seed_stats.loc[5, 'psnr_mean']:.4f} dB. 20 epoch ortalaması {seed_stats.loc[20, 'psnr_mean']:.4f} dB, standart sapma {seed_stats.loc[20, 'psnr_std']:.4f} dB. [Seed analizi](../seeds/reproducibility_report.md).",
        f"İlk optimize seed 42 kaynak eşleştirmesinde {(source.psnr_gain_db > 0).sum()}/10 kaynakta ortalama kazanç pozitif. %95 PSNR aralığı [{gain_low:+.4f}, {gain_high:+.4f}] dB. Validation tekrar kullanıldığı ve yalnızca 10 bağımsız kaynak bulunduğu için çıkarım keşif niteliğinde. [İstatistikler](../validation/statistical_analysis.md).",
        f"İlk optimize seed 42 gamma 1 modelinde {len(failures)} görüntü M2'nin 0,1 dB'den fazla gerisinde. Gate'in kalan M2 hatası ile ortalama korelasyonu {gate.gate_fourier_error_correlation.mean():+.4f}. Sekiz moaré türü, üç severity grubu ve ayrı hata panelleri mevcut. [Tür ve şiddet özeti](../validation/remaining_failure_report.md).",
        "[Temiz görüntü koruması](../clean/clean_preservation_report.md), 10 tekil kaynağı karşılaştırdı. [Runtime ve bellek](../runtime/runtime_report.md) batch 1/2/4, 20 warm-up ve 100 ölçüm içerir. Snapshot bellek değerleri gerçek peak olarak yorumlanmamalı.",
        f"Custom FFT/IFFT 32–1024 boyutlarda ölçüldü. En büyük göreli ileri hata {custom.relative_l2_error.max():.3g}, en büyük göreli gradient hata {gradient_error:.3g}. MPS native FFT/IFFT ölçülen hücre {int(native.status.eq('measured').sum())}/{len(native)}. [FFT raporu](../fft/fft_benchmark_report.md).",
        f"Son doğrulamada {verification['reference_files_matched']} referans SHA-256 ve {verification['earlier_checkpoint_hashes_matched']} önceki checkpoint hash'i eşleşti. [Test özeti](unit_test_summary.txt), [dosya değişiklikleri](changed_files.md), [kalan işler](remaining_tasks.md).",
    ])
    write_report(output / "remaining_tasks.md", "Kalan işler ve kapsam", [
        "Synthetic V3 test split üzerinde final restorasyon ölçümü bu aşamanın kapsamı dışında kaldı. Validation profilleri bu ölçümden önce donduruldu.",
        "Gerçek moaré veri entegrasyonu ve bağımsız sahnelerde genelleme doğrulaması sonraki aşamada. Model seçiminde kullanılan 10 validation kaynağı bağımsız dış doğrulama sağlamaz.",
        "Önceki yarım A1 kaydı interrupted olarak saklandı. Yeni tam iki epoch A1 ayrı kayıtta. Joint ve V3 uzatılmadı. Koşullu deneylerin gerekçeleri ilgili ablation, seed ve optimizasyon raporlarında.",
    ])
    write_report(output / "changed_files.md", "Phase 2 dosya değişiklikleri", [
        "- `python/evaluate.py` cached M2 eşleştirmesi ve gate hata korelasyonları\n- `python/train.py` ve `python/training_resume.py` epoch snapshot, pause ve tam optimizer/scheduler/RNG devamı\n- `python/optimize_hybrid.py` kesinti durumları ve tekrar başlatılabilir koşu kaydı\n- `python/transforms/custom_fft.py` bit-reversal cache'ini normal tensör olarak oluşturarak inference sonrası backward uyumunu korur. FFT matematiği ve normalizasyonu aynı.",
        "- `python/phase2.py` doğrulama, ablasyon ve aşama yürütücüsü\n- `python/phase2_validation.py` kaynak bootstrap, tür/şiddet, kalan hatalar ve paneller\n- `python/phase2_benchmarks.py` temiz kaynak, inference ve FFT benchmark\n- `python/phase2_optimization.py` seed ve gamma karşılaştırması\n- `python/phase2_finalization.py` profiller ve final raporlar",
        "- `python/tests/test_phase2.py` eşleştirilmiş istatistik, scaling ve bit düzeyinde CPU pause/resume doğrulaması\n- `outputs/hybrid_optimization/phase2/` yeni ölçümler ve raporlar. Önceki interrupted satırının durumu deney tablosunda düzeltildi.",
    ])
    shutil.copyfile(PHASE / "reproduce_experiments.sh", output / "reproduce_experiments.sh")
    (output / "reproduce_experiments.sh").chmod(0o755)
    print(f"Final profiles and report saved to {output}", flush=True)
