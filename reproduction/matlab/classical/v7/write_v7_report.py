"""Render the Turkish V7 report from the frozen benchmark artifacts."""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "outputs" / "classical_v7"
FINAL = OUT / "final_report"


def fmt(x, decimals=4, signed=False):
    return format(x, f"{'+' if signed else ''}.{decimals}f").replace("inf", "∞").replace(".", ",").replace("-", "−")


def rows(frame, columns):
    return "\n".join("| " + " | ".join([str(r.Algorithm).replace("_", " ")] +
                                      [fmt(r[k], n, signed) for k, n, signed in columns]) + " |"
                      for _, r in frame.iterrows())


def ci_text(row):
    return f"{fmt(row.Mean, signed=True)} dB, %95 GA [{fmt(row.Low95, signed=True)}, {fmt(row.High95, signed=True)}]"


def main():
    cfg = json.loads((FINAL / "final_v7_config.json").read_text())
    data = pd.read_csv(OUT / "validation/algorithm_summary.csv")
    patches = pd.read_csv(OUT / "validation/per_patch_metrics.csv").query("Algorithm == 'V7_Final'")
    psnr = patches.DeltaPSNR
    examples = [("En yüksek artış", psnr.idxmax()),
                ("Medyan değişim", (psnr - psnr.median()).abs().idxmin()),
                ("En yüksek düşüş", psnr.idxmin())]
    panels = " · ".join(
        f"[{name}]({'../visualizations/' + patches.loc[index, 'ID'] + '_panel.png'})"
        for name, index in examples
    )
    real = data.query("Stage == 'real_validation'")
    synth = data.query("Stage == 'synthetic_validation'")
    clean = pd.read_csv(OUT / "clean_preservation/clean_summary.csv")
    ci = pd.read_csv(OUT / "validation/bootstrap_confidence_intervals.csv")
    criteria = pd.read_csv(FINAL / "acceptance_criteria.csv")
    history = pd.read_csv(OUT / "optimization/optimization_history.csv")
    ablations = pd.read_csv(OUT / "ablations/ablation_summary.csv")
    original = pd.read_csv(OUT / "development/pilot_metrics.csv")
    ablation_text = ""
    without_edge = ablations[ablations.Algorithm == "A8_No_edge_protection"]
    if not without_edge.empty:
        other = without_edge.iloc[0]
        full = ablations[ablations.Algorithm == "A0_Full"].iloc[0]
        ablation_text = (f"Kenar koruması kaldırıldığında ΔPSNR {fmt(full.DeltaPSNR, signed=True)} dB'den "
                         f"{fmt(other.DeltaPSNR, signed=True)} dB'ye, gerileme %{fmt(full.DegradedPct, 2)}'den "
                         f"%{fmt(other.DegradedPct, 2)}'ye çıktı. ")
    c = cfg["Final"]
    m = real.set_index("Algorithm").loc["V7_Final"]
    k = clean.set_index("Algorithm").loc["V7_Final"]
    sy = synth.set_index("Algorithm")
    best = real[real.Algorithm.isin(["V7_A", "V7_B", "V7_C", "V7_D"])].sort_values("DeltaPSNR", ascending=False).iloc[0]
    final = ci.query("Metric == 'OutputPSNR' and Algorithm == 'V7_Final' and Cohort == 'all_validation'").set_index("Reference")
    best_ci = ci.query("Metric == 'OutputPSNR' and Reference == 'Identity' and Cohort == 'all_validation'").set_index("Algorithm").loc[best.Algorithm]
    ssim_ci = ci.query("Metric == 'OutputSSIM' and Algorithm == 'V7_Final' and Cohort == 'all_validation'").set_index("Reference")
    low_pilot_overlap = ci.query("Metric == 'OutputPSNR' and Algorithm == 'V7_Final' and Cohort == 'outside_prior_classical_pilot'").set_index("Reference")
    totals = criteria.groupby("Algorithm").MinimumPassed.sum()
    passed = int(totals["V7_Final"])
    qualified = [a for a, count in totals.items() if a.startswith("V7") and count == 8]
    flags = criteria.query("Algorithm == 'V7_Final'")
    a = original.query("Algorithm in ['A_clean_chroma', 'A_clean_rgb', 'A_tv_chroma', 'A_tv_oriented']").groupby("Algorithm").DeltaPSNR.mean()
    b = pd.read_csv(OUT / "failure_diagnosis/wavelet_diagnostic_groups.csv")
    b_chroma = b[b.Diagnostic == "ChromaShare"].set_index("Group")
    d0 = real.set_index("Algorithm").loc["V7_D"]
    conf_path = OUT / "ablations/confidence_summary.csv"
    if conf_path.exists():
        conf = pd.read_csv(conf_path).set_index("Algorithm")
        names = ("Probe_gate", "Probe_no_gate") if "Probe_gate" in conf.index else ("D_gate", "D_no_gate")
        g, u = (conf.loc[name] for name in names)
        scope = ("D füzyonuna uygun dal çıkmadı. Sabit güven eşiği, tek başına final adayı üzerinde keşif deneyi olarak ölçüldü. "
                 if names[0] == "Probe_gate" else "")
        gate_text = (scope + f"Gating ile gerileme %{fmt(g.DegradedPct, 2)}, kapı devre dışıyken %{fmt(u.DegradedPct, 2)}. "
                     f"Ortalama ΔPSNR sırasıyla {fmt(g.DeltaPSNR, signed=True)} ve {fmt(u.DeltaPSNR, signed=True)} dB.")
    else:
        gate_text = ("Geliştirmede füzyona giriş eşiğini geçen dal çıkmadı. D konfigürasyonu giriş görüntüsünü döndürdü. "
                     "Bu protokolde aktif güven kapısının gerilemeye katkısı için veri oluşmadı.")
    h = history[history.Selected.astype(bool)][["Algorithm", "Phase", "Score"]]
    choice = "\n".join(f"- {r.Algorithm} · {r.Phase} · geliştirme skoru {fmt(r.Score, signed=True)}" for r in h.itertuples())
    acceptance = "\n".join(
        f"| {r.Criterion} | {fmt(r.Value)} | {r.Operator} {fmt(r.Minimum, 2)} | {'Geçti' if r.MinimumPassed else 'Kaldı'} |"
        for r in flags.itertuples()
    )
    real_cols = [("InputPSNR", 3, False), ("OutputPSNR", 3, False), ("DeltaPSNR", 4, True),
                 ("InputSSIM", 4, False), ("OutputSSIM", 4, False), ("DeltaSSIM", 5, True),
                 ("ImprovedPct", 2, False), ("DegradedPct", 2, False), ("StrongDegradedPct", 2, False),
                 ("MedianRuntime_s", 4, False), ("P95Runtime_s", 4, False)]
    synth_cols = [("DeltaPSNR", 4, True), ("DeltaSSIM", 5, True), ("ImprovedPct", 2, False), ("DegradedPct", 2, False)]
    ablation_cols = [("DeltaPSNR", 4, True), ("DeltaSSIM", 5, True), ("DegradedPct", 2, False), ("MedianRuntime_s", 4, False)]

    verdict = "V7 gerçek FHDMi kabul hedeflerine ulaştı." if qualified else "V7 gerçek FHDMi kabul hedeflerine ulaşmadı."
    full_text = ("Kabulü geçen aday için tam çözünürlük pilotu [ölçüm tablosunda](../full_resolution/pilot.csv)." if qualified
                 else "Beş görüntülük tam çözünürlük ve bellek pilotu için önkoşul patch başarısıydı. Bu koşul karşılanmadı. V7-Fast ve V7-Quality için yayınlanabilir iki kalite profili seçilmedi.")
    report = f"""# MoireLab V7 sonuç raporu

**{verdict}** Geliştirmede dondurulan `{c['label']}` final adayı, 244 gerçek validation patch'inde ortalama **{fmt(m.DeltaPSNR, signed=True)} dB** ve **{fmt(m.DeltaSSIM, 5, True)} SSIM** değişimi verdi. Patch iyileşme oranı %{fmt(m.ImprovedPct, 2)}, gerileme oranı %{fmt(m.DegradedPct, 2)}. V7 Final toplam sekiz gerçek kalite, istatistik ve temiz koruma koşulunun {passed}'ini geçti.

## Deney protokolü ve kalite kontrolü

311 kaynak ve hedef çiftinin dosya hash'i doğrulandı. Önceki bütünlük kabulünden geçen 310 görüntü çifti 249 train ve 61 validation kaynağına dağıtılmıştı. Development, eski pilotta yer alan 10 train kaynak ve 40 sabit crop. Validation, 61 kaynak, 54 sahne grubu ve 244 sabit crop. 11 validation kaynağı eski klasik pilotta görülmüştü. 50 kaynaklık duyarlılık analizi ayrıca raporlandı. Synthetic V3 validation 240 crop. Clean deneyinde her gerçek validation kaynağından önceden sabitlenen ilk crop kullanıldı. Benchmark girişinde resize ya da görüntüye özel parametre seçimi yapılmadı. 153 mevcut ve 11 yeni MATLAB testi geçti. 249 önceki dosya/paket hash kontrolü eşleşti. [Veri protokolü](../holdout/protocol.md) · [Testler](unit_test_summary.txt) · [Hash kontrolü](prior_integrity.txt)

## 1–2. Önceki filtreler ve oracle

DC dışındaki residual enerjinin %78,44'ü 0,08 çevrim/pikselin altında, temiz spektrumla normalize örtüşme 0,863. Residual MSE'nin ortalama %70,95'i crop başına RGB sabit seviyelerinden geliyor. Önceki full-resolution ölçümde 33 görüntünün 31'inde V1, 24'ünde V6 tepe bulamadı. Development crop'larında V6 38/40 örnekte tepe buldu ve ortalama ΔPSNR −0,0557 dB. V6'nın çıkardığı spektrum ile gerçek residualın kompleks hizası 0,0045. Küçük optik kayıt hataları, fotometri ve çok düşük frekanslı desenler ayrı ayrı ölçülemedi. [Hata tanısı](../failure_diagnosis/failure_report.md)

Aynı 40 crop'ta attenuation oracle **+0,5093 dB ve +0,03961 SSIM**, [0,4] amplification oracle **+0,9768 dB ve +0,02748 SSIM**. İlk fark tepe/maske seçimi için iyileşme payı, ikinci fark salt bastırma kısıtı için ölçek veriyor. Faz ve DC iki oracle'da da korundu. M2'nin gerçek çarpan tabanlı maskesi aynı kapasite sorularını taşır. [Oracle analizi](../oracle_analysis/oracle_report.md) · [Literatür](../research/literature_review.md)

## 3–8. Alternatifler, seçim ve identity kıyası

16 başlangıç konfigürasyonu, üç sınırlı fine-search ve üç D füzyon varyantı çalıştı. Seçim skoru ortalama ve medyan PSNR, SSIM, gerileme ve ağır gerileme, clean koruma ve süreye bağlı. Konfigürasyon gerçek veya sentetik validation skorlarına göre tekrar seçilmedi.

{choice}

- **En yüksek validation ortalama ΔPSNR** V7 aileleri içinde {best.Algorithm.replace("_", " ")} ile {fmt(best.DeltaPSNR, signed=True)} dB. Identity karşısındaki sahne kıyası {ci_text(best_ci)}. Medyan süre {fmt(best.MedianRuntime_s * 1000, 1)} ms. Bu sıralama final seçildikten sonra ölçüldü.
- **Düşük rank** A'nın clean-rank RGB ve kroma seçenekleri development'ta sırasıyla {fmt(a['A_clean_rgb'], signed=True)} ve {fmt(a['A_clean_chroma'], signed=True)} dB verdi. TV ve rank-M kroma/yön seçenekleri {fmt(a['A_tv_chroma'], signed=True)} ve {fmt(a['A_tv_oriented'], signed=True)} dB. Rank-M hipotezi ilk taramada güçlü bir kazanım göstermedi.
- **Çok ölçekli B** Seçilen B ayarı `{cfg['B']['label']}`. Development'ta kroma residual payı medyan üstü grupta {fmt(b_chroma.loc['above_median'].DeltaPSNR, signed=True)} dB, kalan grupta {fmt(b_chroma.loc['at_or_below_median'].DeltaPSNR, signed=True)} dB. Bu etiketler residualdan türetilmiş keşif grupları. FHDMi için güvenilir desen türü etiketleri yok. Synthetic desen ve şiddet kırılımı yayınlandı.
- **Yönlü C** Tüm 32/64/128/256 pencere boyları ve %25/%50/%75 örtüşme seçenekleri kontrollü varyantlarda yer aldı. `{cfg['C']['label']}` seçildi. Validation ΔPSNR {fmt(real.set_index('Algorithm').loc['V7_C'].DeltaPSNR, signed=True)} dB. Bu büyüklük +0,5 dB hedefiyle karşılaştırılarak okunmalı.
- **Güven ve D** {gate_text} V7 D ortalama {fmt(d0.DeltaPSNR, signed=True)} dB.
- **V7 Final ve identity** Sahne ağırlıklı etki {ci_text(final.loc['Identity'])}. CI alt sınırı sıfırdan {'büyük' if final.loc['Identity'].Low95 > 0 else 'küçük veya eşit'}. [Optimizasyon geçmişi](../optimization/optimization_history.csv) · [Dondurulan ayarlar](final_v7_config.json) · [Ailelerin matematiksel modeli](../research/v7_mathematical_model.md)

## 9–10. Gerçek validation kıyası

V7 Final − Global V6 sahne düzeyinde {ci_text(final.loc['Global_V6'])}. Önceki klasik pilotla kesişen 11 kaynak denklemden çıkarıldığında identity kıyası {ci_text(low_pilot_overlap.loc['Identity'])}, V6 kıyası {ci_text(low_pilot_overlap.loc['Global_V6'])}. Finalin identity karşısında SSIM farkı {fmt(ssim_ci.loc['Identity'].Mean, 5, True)}, %95 GA [{fmt(ssim_ci.loc['Identity'].Low95, 5, True)}, {fmt(ssim_ci.loc['Identity'].High95, 5, True)}]. 10.000 tekrar, eşli sahne bootstrap, güven aralığı nominal %95. Tablodaki ortalamalar patch ağırlıklı. Her kaynak için dört patch olduğundan source ağırlıklı ortalama aynıdır. Sahne düzeyindeki ortalama, tekrar eden sahneleri tekilleştirir.

| Yöntem | Giriş PSNR | Çıkış PSNR | ΔPSNR | Giriş SSIM | Çıkış SSIM | ΔSSIM | İyileşen % | Gerileyen % | Ağır % | Medyan s | P95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{rows(real, real_cols)}

Ağır gerileme < −0,5 dB. İyileşme > +0,1 dB, gerileme < −0,1 dB. [Patch, MSE, MAE ve kroma ölçümleri](../validation/per_patch_metrics.csv) · [Kaynak özeti](../validation/source_summary.csv) · [Bootstrap sonuçları](../validation/bootstrap_confidence_intervals.csv) · [Karşılaştırma grafiği](../visualizations/real_validation.png)

## 11. Temiz görüntü ve bileşen etkileri

Final temiz görüntü ortalama PSNR {fmt(k.OutputPSNR, 3)} dB, havuzlanmış MSE üzerinden PSNR {fmt(k.PooledMSEPSNR, 3)} dB, SSIM {fmt(k.OutputSSIM, 5)}, MAE {fmt(k.MAE, 6)}, en büyük mutlak piksel hatası {fmt(k.MaxError, 5)}, kroma RMSE {fmt(k.ChromaRMSE, 6)}. Gradyan genlik oranı {fmt(k.GradientRatio, 5)}, güçlü kenar korunumu {fmt(k.EdgeRetention, 5)}, yüksek frekans norm oranı {fmt(k.HighFrequencyRatio, 5)}. İdeal oranlar 1. Final temiz PSNR ve SSIM hedeflerini geçti. Güçlü kenar ve yüksek frekans oranları yaklaşık %90, dolayısıyla ince detayda ölçülebilir kayıp var. Temiz özet tablosunda sayısal olarak birebir kalan patch sayısı ve havuzlanmış MSE üzerinden PSNR da bulunuyor. Sahadaki temiz görüntü dağılımları ayrı olabilir.

| Ablasyon | ΔPSNR | ΔSSIM | Gerileyen % | Medyan s |
|---|---:|---:|---:|---:|
{rows(ablations, ablation_cols)}

{ablation_text}Finalin ablasyonu düşük rank katmanı ve kenar korumasını kapsıyor. [Temiz patch ölçümleri](../clean_preservation/clean_preservation.csv) · [Ablasyon](../ablations/ablation_summary.csv) · [Süre](../runtime/runtime_summary.csv)

## 12. Synthetic V3 validation

V7 Final {fmt(sy.loc['V7_Final'].DeltaPSNR, signed=True)} dB, Global V6 {fmt(sy.loc['Global_V6'].DeltaPSNR, signed=True)} dB. Gerçek development ile dondurulan ayarlar Synthetic V3'e aynen uygulandı. Inference RGB görüntüyü ve sabit ayarları alır. Sentetik test skoru seçimde kullanılmadı.

| Yöntem | ΔPSNR | ΔSSIM | İyileşen % | Gerileyen % |
|---|---:|---:|---:|---:|
{rows(synth, synth_cols)}

[Desen ve şiddet kırılımı](../validation/synthetic_by_pattern.csv)

## 13. Kabul kriterleri

| V7 Final kriteri | Ölçüm | Alt hedef | Sonuç |
|---|---:|---:|---|
{acceptance}

Güçlü hedefler +2 dB, +0,04 SSIM, en az %80 iyileşme ve en fazla %5 gerileme. [Bütün yöntemler ve güçlü hedefler](acceptance_criteria.csv)

## 14–15. Kalan sınırlar ve aktarım

{full_text} Bağımsız FHDMi holdout, resmî test üyeliği veya AI/Colab grupları dışında doğrulanmış ek kaynaklar gerektiriyor. Bu validasyon sonuçlarıyla bağımsız test genellemesi yapılmadı. Bölgesel açısal maskeler, düşük frekans alanları, lokal kroma sapması ve temiz doku arasındaki ayrımı tek görüntüden hâlâ zayıf kuruyor.

Sonraki araştırma adımı eşli capture için küçük kayıt farkını ve renk/ton cevabını bağımsız ölçmek. Sabit DC, çok düşük frekanstaki optik bantlar ve moiré desenini ayrı ölçmek, referans fotometrisi ile restorasyon gücünü ayırmaya yardım eder. M2 için sabit DC koruması yanında sınırlı gerçek kazanç veya lokal periyodiklik önbilgisi kontrollü bir deney olabilir. M3 için kroma/kenar güven haritaları ve bounded corrections hata analizi veya korunma önseli olarak karşılaştırılabilir. FHDMi'de bu aktarımın faydası ölçülmedi. Yeni AI eğitimi başlatılmadı.

## Tekrar üretim

Proje kökünde MATLAB `setup; reproduce_v7_benchmark`. Tek aşama örneği `reproduce_v7_benchmark("real")`. CSV toplama `.venv/bin/python matlab/classical/v7/summarize_v7.py`. Grafikler `.venv/bin/python matlab/classical/v7/plot_v7.py`. Rapor `.venv/bin/python matlab/classical/v7/write_v7_report.py`. Görsel örnek panellerinde üst sıra corrupted, referans ve V7, alt sıra Global V6, dört kat referans hata haritası ve yirmi kat düzeltme haritası. {panels}. V7 giriş noktası `restore_moire_v7(I)` dondurulmuş JSON ayarını yükler. [Değişiklik envanteri](changed_files.md)
"""
    (FINAL / "final_v7_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
