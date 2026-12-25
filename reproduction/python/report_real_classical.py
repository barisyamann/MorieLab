"""Aggregate the measured FHDMi pilot and build a Turkish report."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from config import PROJECT_ROOT

OUT = PROJECT_ROOT / "outputs/real_classical_benchmark_v1"
DATA = PROJECT_ROOT / "data/real_v1_pilot"
SYN = PROJECT_ROOT / "outputs/classical_v6/final_v6_Jrt3tR/algorithm_summary.csv"
FAST, GLOBAL = "fast_v1", "v6_statistical_reconstruction"
LOCAL = GLOBAL + "_local"
METHODS = ["identity", FAST, "v2", "v3", "v4", "v5", "v6_statistical", "v6_reconstruction_only", GLOBAL, LOCAL]


def load(path):
    return pd.read_csv(path, dtype={"ID": str, "PairID": str, "SourceID": str})


def read(label, filename="per_patch_metrics.csv"):
    raw = load(OUT / label / filename)
    return raw, raw[raw.Status.eq("ok")].copy()


def summary(frame, raw):
    result = frame.groupby("Algorithm").agg(
        Samples=("ID", "size"), Sources=("SourceID", "nunique"), MeanInputPSNR=("InputPSNR", "mean"),
        MeanPSNR=("OutputPSNR", "mean"), MedianPSNR=("OutputPSNR", "median"), StdPSNR=("OutputPSNR", "std"),
        MeanDeltaPSNR=("DeltaPSNR", "mean"), MedianDeltaPSNR=("DeltaPSNR", "median"),
        MeanSSIM=("OutputSSIM", "mean"), MeanDeltaSSIM=("DeltaSSIM", "mean"), MeanMAE=("MAE", "mean"),
        MeanMSE=("OutputMSE", "mean"), MeanDetectedPeaks=("PeakCount", "mean"),
        MeanMaskSuppression=("MaskSuppressionRatio", "mean"), MeanAttenuation=("MeanAttenuation", "mean"),
        MedianRuntime_ms=("Runtime_ms", "median"), P95Runtime_ms=("Runtime_ms", lambda x: x.quantile(.95)),
        WorstDeltaPSNR=("DeltaPSNR", "min"), BestDeltaPSNR=("DeltaPSNR", "max"),
        WorstID=("DeltaPSNR", lambda x: frame.loc[x.idxmin(), "ID"]),
        BestID=("DeltaPSNR", lambda x: frame.loc[x.idxmax(), "ID"]),
    )
    for name, mask in {
        "Improved": frame.DeltaPSNR > .1, "Unchanged": frame.DeltaPSNR.abs() <= .1,
        "Degraded": frame.DeltaPSNR < -.1, "StrongDegradation": frame.DeltaPSNR < -1,
    }.items():
        result[name + "Count"] = mask.groupby(frame.Algorithm).sum()
        result[name + "Pct"] = 100 * mask.groupby(frame.Algorithm).mean()
    for field, name in (("PeakCount", "ZeroPeakCases"), ("MaskSuppressionRatio", "IdentityMaskCases")):
        measured = frame.dropna(subset=[field])
        result[name] = measured[field].eq(0).groupby(measured.Algorithm).sum()
    result["TechnicalErrors"] = raw.Status.ne("ok").groupby(raw.Algorithm).sum()
    return result.reindex([name for name in METHODS if name in result.index])


def source_summary(frame):
    return frame.groupby(["Algorithm", "SourceID"]).agg(
        Patches=("ID", "size"), MeanPSNR=("OutputPSNR", "mean"), MeanDeltaPSNR=("DeltaPSNR", "mean"),
        MeanSSIM=("OutputSSIM", "mean"), MeanDeltaSSIM=("DeltaSSIM", "mean"), MeanRuntime_ms=("Runtime_ms", "mean"),
    ).reset_index()


def bootstrap(frame, label):
    eligible = frame[frame.Algorithm.isin([FAST, GLOBAL])]
    paired = eligible.pivot(index=["ID", "SourceID"], columns="Algorithm", values=["OutputPSNR", "OutputSSIM"]).dropna()
    difference = pd.DataFrame({name: paired[field][GLOBAL] - paired[field][FAST]
                               for field, name in (("OutputPSNR", "PSNR"), ("OutputSSIM", "SSIM"))})
    by_source = difference.groupby(level="SourceID").mean()
    v = by_source.to_numpy()
    draws = np.random.default_rng(20261214).integers(0, len(v), (10000, len(v)))
    slopes = v[draws].mean(axis=1)
    by_source.to_csv(OUT / "statistical_analysis" / f"paired_{label}_source_differences.csv")
    return pd.DataFrame({
        "Evaluation": label, "Metric": by_source.columns, "Sources": len(v), "PairedSamples": len(paired),
        "MeanDifference": v.mean(axis=0), "CI_Lower": np.quantile(slopes, .025, axis=0),
        "CI_Upper": np.quantile(slopes, .975, axis=0), "PositiveSources": (v > 0).sum(axis=0),
        "Iterations": 10000, "Seed": 20261214,
    })


def runtime(frame, label):
    fields = ["Runtime_ms", "Fourier_ms", "Detection_ms", "Mask_ms", "Filtering_ms", "IFFT_ms"]
    result = frame.groupby("Algorithm")[fields].agg(["median", lambda values: values.quantile(.95)])
    result.columns = [f"{'Median' if stat == 'median' else 'P95'}_{column}" for column, stat in result.columns]
    result.insert(0, "Evaluation", label)
    return result


def preservation(frame):
    data = frame.assign(FilterActivity=frame.MaxPixelError > 1 / 255)
    result = data.groupby("Algorithm").agg(
        Scenes=("SourceID", "nunique"), IdentityPSNR=("OutputPSNR", "mean"), IdentitySSIM=("OutputSSIM", "mean"),
        MSE=("OutputMSE", "mean"), MAE=("MAE", "mean"), MaxPixelError=("MaxPixelError", "max"),
        MeanPeaks=("PeakCount", "mean"), FalseFilteringActivity=("FilterActivity", "mean"),
        MeanSuppression=("MaskSuppressionRatio", "mean"), MeanColorDeviation=("MeanColorDeviation", "mean"),
        ExactIdentityCount=("OutputMSE", lambda errors: errors.eq(0).sum()),
    )
    result["PSNRFromMeanMSE"] = np.inf
    changed = result.MSE > 0
    result.loc[changed, "PSNRFromMeanMSE"] = -10 * np.log10(result.loc[changed, "MSE"])
    return result


def save(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / "visualizations" / (filename + ".png"), dpi=135, bbox_inches="tight")
    plt.close(fig)


def bars(values, ylabel, filename):
    fig, axis = plt.subplots(figsize=(10, 4.5))
    values.plot.bar(ax=axis, rot=26)
    axis.set_ylabel(ylabel)
    if values.ndim == 2:
        axis.legend(fontsize=8)
    save(fig, filename)


def plots(frame, score, comparison, matched, clean, source):
    bars(score.MeanPSNR, "PSNR (dB)", "01_classical_psnr")
    bars(score.MeanSSIM, "SSIM", "02_classical_ssim")
    bars(comparison[["SyntheticDeltaPSNR", "RealDeltaPSNR"]], "Mean change (dB)", "03_synthetic_real_psnr")
    bars(comparison[["SyntheticDeltaSSIM", "RealDeltaSSIM"]], "Mean SSIM change", "04_synthetic_real_ssim")
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in (FAST, GLOBAL, LOCAL):
        selection = source[source.Algorithm.eq(name)].sort_values("SourceID")
        ax.plot(np.arange(len(selection)), selection.MeanDeltaPSNR, label=name)
    ax.set(xlabel="Source group index", ylabel="Mean PSNR change (dB)")
    ax.axhline(0, color="gray")
    ax.legend(fontsize=7)
    save(fig, "05_source_gain")
    fig, ax = plt.subplots(figsize=(9, 4))
    ranges = np.linspace(frame.DeltaPSNR.min() - .01, frame.DeltaPSNR.max() + .01, 40)
    for name, group in frame[frame.Algorithm.isin([FAST, GLOBAL, LOCAL, "v4", "v5"])].groupby("Algorithm"):
        ax.hist(group.DeltaPSNR, bins=ranges, histtype="step", label=name)
    ax.set(xlabel="PSNR change (dB)", ylabel="Patch count")
    ax.legend(fontsize=7)
    save(fig, "06_gain_histogram")
    bars(score[["ImprovedPct", "UnchangedPct", "DegradedPct"]], "Patch percentage", "07_outcomes")
    bars(score[["MedianRuntime_ms", "P95Runtime_ms"]], "Restoration only (ms)", "08_runtime")
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, row in score.iterrows():
        ax.scatter(row.MedianRuntime_ms, row.MeanDeltaPSNR, label=name)
    ax.set(xscale="log", xlabel="Median restoration (ms)", ylabel="Mean PSNR change (dB)")
    ax.legend(fontsize=7)
    save(fig, "09_quality_runtime")
    if matched is not None:
        bars(matched, "Matched source mean change (dB)", "10_full_vs_patch")
    if clean is not None:
        bars(clean[["MAE", "MSE"]], "Reference change", "11_clean_preservation")
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, group in frame.dropna(subset=["MeanAttenuation"]).groupby("Algorithm"):
        ax.scatter(group.MeanAttenuation, group.DeltaPSNR, s=7, alpha=.35, label=name)
    ax.set(xlabel="Mean spectral attenuation", ylabel="PSNR change (dB)")
    ax.legend(fontsize=7)
    save(fig, "12_attenuation_gain")


def annotate(path, *labels):
    target = path.with_name(path.stem + "_labeled.png")
    if target.exists():
        return
    with Image.open(path) as image:
        result = Image.new("RGB", (image.width, image.height + len(labels) * 24), "white")
        canvas = ImageDraw.Draw(result)
        for index, row in enumerate(labels):
            top = index * 280
            result.paste(image.crop((0, index*256, image.width, (index+1)*256)), (0, top+24))
            for column, name in enumerate(row):
                canvas.text((column*256+5, top+5), name, fill="black")
        result.save(target)


def label_panels():
    folder = OUT / "failure_analysis"
    file = folder / "panel_scores.csv"
    if file.exists():
        for (group, item_id), rows in load(file).groupby(["Group", "ID"]):
            annotate(folder / f"{group}_{item_id}.png",
                     ["Clean", "Corrupted", *[f"{x.Algorithm}  {x.PSNR:.2f} dB | {x.SSIM:.3f}" for x in rows.itertuples()]],
                     ["", "", "Fast V1 error", "Global V6 error", "Alternative error"],
                     ["", "", "Fast V1 mask", "Global V6 mask", "Alternative mask"])
    for file in (OUT / "frequency_analysis").glob("*_RGB?.png"):
        annotate(file, ["Corrupted", "Clean", "Corrupted spectrum", "Clean spectrum", "Detected peaks"],
                 ["Mask", "Filtered spectrum", "Restored", "Removed component", "Reconstruction error"])
    for file in (OUT / "clean_preservation/representatives").glob("*.png"):
        if file.stem.endswith("_labeled"):
            continue
        annotate(file, ["Clean", "Fast V1", "Global V6"], ["", "Fast V1 error", "Global V6 error"],
                 ["", "Fast V1 mask", "Global V6 mask"])


def conservative_scene_groups():
    path = OUT / "dataset_audit/scene_groups.csv"
    if path.exists():
        return pd.read_csv(path).set_index("SourceID").SceneGroup
    original = load(DATA / "source_manifest.csv").drop_duplicates("SourceID")
    thumbnails = []
    parents = list(range(len(original)))
    for name in original.Original_Target_File:
        with Image.open(name) as image:
            thumbnails.append(np.asarray(image.convert("L").resize((64, 36), Image.Resampling.LANCZOS)) / 255.0)
    def vector(image):
        gray = image.flatten()
        edges = np.concatenate((np.diff(image, axis=0).flatten(), np.diff(image, axis=1).flatten()))
        units = [gray-gray.mean(), edges-edges.mean()]
        return [v / max(np.linalg.norm(v), 1e-12) for v in units]
    vectors = [vector(t) for t in thumbnails]
    def root(index):
        while parents[index] != index:
            index = parents[index]
        return index
    links = []
    ids = original.SourceID.to_list()
    for i in range(len(ids)):
        for j in range(i):
            light = float(vectors[i][0] @ vectors[j][0])
            texture = float(vectors[i][1] @ vectors[j][1])
            difference = float(np.abs(thumbnails[i] - thumbnails[j]).mean())
            if light >= .985 and texture >= .94 and difference <= .04:
                parents[root(i)] = root(j)
                links.append((ids[i], ids[j], light, texture, difference))
    pd.DataFrame(links, columns=["Source1", "Source2", "LuminanceCorrelation", "EdgeCorrelation", "MAE"]).to_csv(
        OUT / "dataset_audit/possible_scene_overlap.csv", index=False)
    groups = pd.Series({name: ids[root(i)] for i, name in enumerate(ids)}, name="SceneGroup")
    groups.rename_axis("SourceID").to_csv(path)
    return groups


def repository_verification():
    manifest = OUT / "dataset_audit/prior_classical_sha256.txt"
    previous = [(PROJECT_ROOT / path, digest) for digest, path in
                (line.split("  ", 1) for line in manifest.read_text().splitlines())]
    sources = load(DATA / "source_manifest.csv")
    originals = [*zip(sources.Original_Source_File, sources.SourceSHA256),
                 *zip(sources.Original_Target_File, sources.TargetSHA256)]
    def verify(entries):
        seen = set()
        for file, expected in entries:
            file = Path(file)
            if file in seen:
                continue
            with file.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f"Hash mismatch: {file}")
            seen.add(file)
        return len(seen)
    status = {"PriorReferenceFilesMatched": verify(previous), "OriginalPilotImagesMatched": verify(originals)}
    (OUT / "final_report/repository_verification.json").write_text(json.dumps(status, indent=2) + "\n")
    return status


def render_report(score, comparison, ci, full, matched, clean, source, scene_count):
    final = OUT / "final_report"
    data = load(DATA / "dataset_summary.csv").iloc[0]
    eligible = score.drop("identity")
    winner = eligible.MeanDeltaPSNR.idxmax()
    best = score.loc[winner]
    status = repository_verification()
    overall = score.MeanDeltaPSNR.idxmax()
    pareto = [row.Index for row in eligible.itertuples()
              if not ((eligible.MeanDeltaPSNR >= row.MeanDeltaPSNR)
                      & (eligible.MedianRuntime_ms <= row.MedianRuntime_ms)
                      & ((eligible.MeanDeltaPSNR > row.MeanDeltaPSNR)
                         | (eligible.MedianRuntime_ms < row.MedianRuntime_ms))).any()]
    interval = ci.query("Evaluation == 'patch' and Metric == 'PSNR'").iloc[0]
    ssim_ci = ci.query("Evaluation == 'patch' and Metric == 'SSIM'").iloc[0]
    best_src = source[source.Algorithm.eq(winner)]
    up, down = (best_src.MeanDeltaPSNR > .1).sum(), (best_src.MeanDeltaPSNR < -.1).sum()
    lines = [
        "# MoireLab FHDMi klasik algoritma pilotu", "",
        f"{int(data.ValidPairs)}/{int(data.CandidatePairs)} aday çift uyumlu. {int(data.Patches)} patch çifti var. Birebir temiz referans hash'leri ve muhafazakâr luminance/kenar benzerliği taramasıyla 65 çift, {scene_count} olası sahne grubunda ele alındı. Yakın kopya taraması farklı kadraj ve güçlü ışık değişimlerini kaçırabilir. Çalışma, yereldeki ilk arşiv parçalarından gelen FHDMi train alt kümesine aittir. [Veri denetimi](../dataset_audit/dataset_integrity_report.md).",
        "",
        f"**En yüksek filtreli patch ortalaması {winner}.** ΔPSNR {best.MeanDeltaPSNR:+.4f} dB, ΔSSIM {best.MeanDeltaSSIM:+.5f}. {int(best.ImprovedCount)}/{int(best.Samples)} patch iyileşti ve {int(best.DegradedCount)} geriledi. Eşik ±0,1 dB. Sahne ortalamalarında aynı eşikle {up} grup iyileşti ve {down} grup geriledi. Medyan saf restorasyon {best.MedianRuntime_ms:.2f} ms. Filtresiz kontrol dahil en yüksek ortalama {overall}.",
        "",
        "| Algoritma | Sentetik ΔPSNR | FHDMi patch ΔPSNR | Sentetik ΔSSIM | FHDMi patch ΔSSIM | Gerileme | Medyan ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples():
        syn = f"{row.SyntheticDeltaPSNR:+.3f}" if pd.notna(row.SyntheticDeltaPSNR) else "—"
        ssim = f"{row.SyntheticDeltaSSIM:+.5f}" if pd.notna(row.SyntheticDeltaSSIM) else "—"
        lines.append(f"| {row.Index} | {syn} | {row.RealDeltaPSNR:+.4f} | {ssim} | {row.RealDeltaSSIM:+.5f} | %{row.RealDegradationPct:.2f} | {row.RealMedianRuntime_ms:.2f} |")
    lines.extend([
        "",
        "Sentetik ve gerçek görüntülerin bozulma, zorluk ve içerik dağılımları farklı. Tablo kendi bozuk girdisine göre farkları eşleştirir. Reconstruction-only için bağımsız sentetik test ölçümü yok. Kıyas klasik modelleri kapsar.",
        "",
        f"**Global V6 − Fast V1.** {int(interval.Sources)} sahne grubunda eşleştirilmiş PSNR farkı {interval.MeanDifference:+.4f} dB. %95 kaynak bootstrap aralığı [{interval.CI_Lower:+.4f}, {interval.CI_Upper:+.4f}]. SSIM farkı {ssim_ci.MeanDifference:+.5f}, aralık [{ssim_ci.CI_Lower:+.5f}, {ssim_ci.CI_Upper:+.5f}]. 10.000 yeniden örneklemede aynı gruptaki patch'ler birlikte tutuldu. [İstatistikler](../statistical_analysis/bootstrap_confidence_intervals.csv).",
        "",
        f"**Bileşenler.** Fast V1 ortalama {score.loc[FAST,'MeanDetectedPeaks']:.2f} tepe bildirdi. Gerçek moiré koordinatları bilinmediğinden bunlar tespit adaylarıdır. V6 statistical-only ile global reconstruction arasındaki patch ΔPSNR farkı {score.loc[GLOBAL,'MeanDeltaPSNR']-score.loc['v6_statistical','MeanDeltaPSNR']:+.4f} dB. Global V6'ya yerel aşama eklemenin farkı {score.loc[LOCAL,'MeanDeltaPSNR']-score.loc[GLOBAL,'MeanDeltaPSNR']:+.4f} dB. V5'in ΔPSNR'si {score.loc['v5','MeanDeltaPSNR']:+.4f} dB. V5 birkaç bileşeni değiştirdiğinden renk işlemenin katkısı tek başına ayrıştırılamaz.",
        "",
        f"**Hız ve kalite.** Ölçülen patch kalite ve süre Pareto kümesi {', '.join(pareto)}. Süreler I/O, metrik, PNG yazımı ve tam görüntüdeki dış padding/crop adımlarını dışarıda bırakır. Maskenin veya süre ayrımının döndürülmediği alanlar boş. WorkingDetailBytes döndürülen MATLAB detay yapısının boyutudur. Süreç bellek zirvesi ölçülmedi. [Zamanlama](../runtime/runtime_summary.csv).",
    ])
    if full is not None:
        lines.extend(["", "**Tam çözünürlük.** Fast V1 ve Global V6, orijinal çıktı boyutunda ölçüldü. Radix-2 çalışma boyutuna sağ ve alt yansıtma yapıldı. Pilot süresiyle belirlenen deterministik bütçe kullanıldı. Aynı kaynaklarda patch PSNR ortalaması ve bütün görüntü PSNR'si farklı ölçümlerdir."])
        for name, row in matched.iterrows():
            lines.append(f"- {name}, {int(full.loc[name,'Samples'])} tam görüntü. Patch ΔPSNR {row.PatchMeanDeltaPSNR:+.4f} dB, tam görüntü ΔPSNR {row.FullMeanDeltaPSNR:+.4f} dB. Tam görüntü medyanı {full.loc[name,'MedianRuntime_ms']:.0f} ms. {int(full.loc[name,'ImprovedCount'])} görüntü iyileşti, {int(full.loc[name,'DegradedCount'])} geriledi. Tepe sayısı sıfır olan {int(full.loc[name,'ZeroPeakCases'])} görüntü.")
    else:
        lines.extend(["", "Tam çözünürlük için tamamlanmış ölçüm bulunmuyor."])
    if clean is not None:
        lines.extend(["", f"**Temiz referans koruması.** Birebir temiz referans başına bir 256×256 doğal crop. Fast V1 kimlik MAE {clean.loc[FAST,'MAE']:.6f}, Global V6 {clean.loc[GLOBAL,'MAE']:.6f}. Bir kuantalama adımından büyük piksel değişimi filtre etkinliği olarak işaretlendi. Birebir çıktıların PSNR değeri sonsuz olduğundan aritmetik PSNR ortalaması da sonsuz olabilir. ExactIdentityCount ve ortalama MSE üzerinden hesaplanan PSNR değişimi yorumlamayı kolaylaştırır. Referanslardaki olası kalıntılar nedeniyle bunlar kesin yanlış tepe sayıları değildir. [Temiz koruma](../clean_preservation/clean_preservation_summary.csv)."])
    else:
        lines.extend(["", "Temiz referans için tamamlanmış ölçüm bulunmuyor."])
    descriptor = OUT / "frequency_analysis/frequency_descriptors.csv"
    if descriptor.exists():
        spectrum = pd.read_csv(descriptor)
        lines.extend(["", f"**Frekans ve hata panelleri.** Seçilen uç örneklerde görüntü−referans farkı enerjisinin düşük frekans payı %{100*spectrum.LowFrequencyDifferenceEnergy.mean():.2f}, en enerjik 16 bin payı %{100*spectrum.Top16DifferenceEnergy.mean():.2f}. Bu fark moiré yanında hizalama, renk ve görüntüleme farklarını da içerir. RGB ayrı incelemeleri kalıntı, maskelenen alan ve yanlış bastırma örneklerini gösterir. [Frekans panelleri](../frequency_analysis) · [Uç örnekler](../failure_analysis)."])
    if (OUT / "frequency_analysis/spectral_notes.md").exists():
        lines.append("[Örnek bazlı spektral gözlemler](../frequency_analysis/spectral_notes.md).")
    sampled = OUT / "frequency_analysis/synthetic_real_spectrum_sample.csv"
    if sampled.exists():
        spectra = pd.read_csv(sampled).groupby("Dataset")[["Top16Share", "LocalRmsCV", "ChromaticShare"]].median()
        real_spec, synthetic_spec = spectra.loc["FHDMi"], spectra.loc["Synthetic V3"]
        lines.extend(["", f"Sabit kapsama örneklerinde ilk 16 binin medyan enerji payı FHDMi %{100*real_spec.Top16Share:.2f}, Synthetic V3 %{100*synthetic_spec.Top16Share:.2f}. Yerel RMS değişim katsayısı sırasıyla {real_spec.LocalRmsCV:.3f} ve {synthetic_spec.LocalRmsCV:.3f}. Kromatik fark payları %{100*real_spec.ChromaticShare:.2f} ve %{100*synthetic_spec.ChromaticShare:.2f}. Bunlar frekans yayılımı, yerellik ve renk farkı göstergeleridir. [Sabit spektrum örnekleri](../frequency_analysis/synthetic_real_spectrum_sample.csv)."])
    test = final / "unit_test_summary.txt"
    if test.exists():
        lines.extend(["", "MATLAB testleri " + test.read_text().strip() + ". [Test çıktısı](unit_test_summary.txt)."])
    lines.extend([
        "",
        f"**Sınırlar ve sonraki eğitim hedefi.** En yüksek patch ortalamasını veren yöntemde bile {int(best.DegradedCount)} patch bozuk girdiye göre geriledi. Bu pilot tek başına genel gerçek dünya yeterliliğini kanıtlamaz. Sahneye göre ayrılmış bir sonraki eğitimde M1 için yerel renk bantları ve temiz doku, M2 için ayrık tepelerin ötesindeki geniş spektral enerji, M3 için de zayıf moiré durumunda gereksiz spatial correction ve referans koruması ayrı ölçülmeli.",
        "",
        f"Patch teknik hata kaydı toplamı {int(score.TechnicalErrors.sum())}. Teknik hatalar ham ölçümde, PSNR gerilemeleri failure CSV'sinde saklandı. {status['PriorReferenceFilesMatched']} önceki referans dosyası ve {status['OriginalPilotImagesMatched']} özgün pilot görseli için SHA-256 eşleşti.",
        "",
        "Pilot dosyaları henüz yoksa proje kökünde önce python/prepare_real_classical.py kullanılır. MATLAB yoluna matlab/experiments eklenip reproduce_benchmark çağrılır. Son özetler python/report_real_classical.py ile üretilir. MATLAB komutu görüntü başına kayıtları yeniden kullanır.",
    ])
    (final / "real_classical_report.md").write_text("\n".join(lines) + "\n")
    (final / "changed_files.md").write_text(
        "# Eklenen dosyalar\n\n"
        "- python/prepare_real_classical.py – PNG denetimi, ID eşleştirme, hizalama taraması ve patch üretimi.\n"
        "- matlab/experiments/reproduce_benchmark.m – dondurulmuş MATLAB yöntemleri ve görüntü başına atomik kayıt.\n"
        "- matlab/experiments/real_classical_panels.m – görsel ve spektral örnekler.\n"
        "- python/report_real_classical.py – ölçümlerden istatistik ve grafikler.\n"
        "- data/real_v1_pilot/ – manifest, sembolik bağlantılar ve bağımsız patch PNG'leri.\n"
        "- outputs/real_classical_benchmark_v1/ – yeni ölçümler ve raporlar.\n"
    )


def main():
    for folder in ("final_report", "statistical_analysis", "runtime", "visualizations", "failure_analysis"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    raw, patch = read("patch_benchmark")
    if len(raw) != 10 * len(load(DATA / "patches_256/metadata.csv")) or raw.duplicated(["ID","Algorithm"]).any():
        raise ValueError("Incomplete or duplicate patch benchmark cells.")
    scenes = conservative_scene_groups()
    patch["ExactSourceID"] = patch.SourceID
    patch.SourceID = patch.SourceID.map(scenes)
    assert patch.SourceID.notna().all() and patch.DeltaPSNR.notna().all()
    values = patch.DeltaPSNR
    patch["Category"] = np.select([values>1, values>.1, values>=-.1, values>=-1],
        ["strong_improvement", "improvement", "unchanged", "degradation"], default="strong_degradation")
    patch.to_csv(OUT / "patch_benchmark/per_patch_metrics_analyzed.csv", index=False)
    score, source = summary(patch, raw), source_summary(patch)
    score["SourceMeanDeltaPSNR"] = source.groupby("Algorithm").MeanDeltaPSNR.mean()
    score["SourceMeanDeltaSSIM"] = source.groupby("Algorithm").MeanDeltaSSIM.mean()
    score.to_csv(OUT / "patch_benchmark/algorithm_summary.csv")
    source.to_csv(OUT / "patch_benchmark/source_summary.csv", index=False)
    failures = patch[patch.DeltaPSNR < -.1].sort_values(["Algorithm","DeltaPSNR"])
    failures.to_csv(OUT / "failure_analysis/failure_cases.csv", index=False)
    failures.groupby("Algorithm").agg(
        Failures=("ID", "size"), MeanDeltaPSNR=("DeltaPSNR", "mean"), MeanDeltaSSIM=("DeltaSSIM", "mean"),
        MeanAttenuation=("MeanAttenuation", "mean"), MeanMaskSuppression=("MaskSuppressionRatio", "mean"),
        MeanClipping=("ClippingRatio", "mean"), MeanColorDeviation=("MeanColorDeviation", "mean"),
    ).to_csv(OUT / "failure_analysis/failure_summary_by_algorithm.csv")
    syn = pd.read_csv(SYN).set_index("Algorithm")
    comparison = score[["MeanDeltaPSNR","MeanDeltaSSIM","DegradedPct","MedianRuntime_ms"]].rename(
        columns={"MeanDeltaPSNR":"RealDeltaPSNR","MeanDeltaSSIM":"RealDeltaSSIM",
                 "DegradedPct":"RealDegradationPct","MedianRuntime_ms":"RealMedianRuntime_ms"})
    comparison = comparison.join(syn[["MeanDeltaPSNR","MeanDeltaSSIM"]].rename(
        columns={"MeanDeltaPSNR":"SyntheticDeltaPSNR","MeanDeltaSSIM":"SyntheticDeltaSSIM"}))
    comparison.to_csv(OUT / "final_report/synthetic_vs_real_comparison.csv")
    ci = bootstrap(patch, "patch")
    times = [runtime(patch, "patch")]
    full = matched = clean = None
    if (OUT / "full_resolution_benchmark/per_image_metrics.csv").exists():
        fr, fq = read("full_resolution_benchmark", "per_image_metrics.csv")
        fq.SourceID = fq.SourceID.map(scenes)
        full = summary(fq, fr)
        full.to_csv(OUT / "full_resolution_benchmark/algorithm_summary.csv")
        times.append(runtime(fq, "full_resolution"))
        relevant = patch.merge(fq[["PairID","Algorithm"]].drop_duplicates(),
                               on=["PairID","Algorithm"], validate="many_to_one")
        matched = relevant.groupby(["Algorithm","PairID"]).DeltaPSNR.mean().groupby(level=0).mean().to_frame("PatchMeanDeltaPSNR")
        matched["FullMeanDeltaPSNR"] = fq.groupby("Algorithm").DeltaPSNR.mean()
        matched.to_csv(OUT / "full_resolution_benchmark/full_vs_patch.csv")
        ci = pd.concat([ci, bootstrap(fq, "full_resolution")], ignore_index=True)
    if (OUT / "clean_preservation/per_patch_metrics.csv").exists():
        _, rows = read("clean_preservation")
        clean = preservation(rows)
        clean.to_csv(OUT / "clean_preservation/clean_preservation_summary.csv")
    pd.concat(times).to_csv(OUT / "runtime/runtime_summary.csv")
    ci.to_csv(OUT / "statistical_analysis/bootstrap_confidence_intervals.csv", index=False)
    plots(patch, score, comparison, matched, clean, source)
    label_panels()
    render_report(score, comparison, ci, full, matched, clean, source, scenes.nunique())


if __name__ == "__main__":
    main()
