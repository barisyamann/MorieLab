"""Build the V8 Turkish report and reproducible diagnostic tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "outputs" / "classical_v8"


def f(value, n=4, sign=False):
    if round(value, n) == 0:
        value = 0.0
    return format(value, f"{'+' if sign else ''}.{n}f").replace(".", ",").replace("-", "−")


def scene_interval(data, value):
    means = data.groupby("SceneID")[value].mean().to_numpy()
    index = np.random.default_rng(8802).integers(len(means), size=(10000, len(means)))
    low, high = np.quantile(means[index].mean(axis=1), [.025, .975])
    return pd.Series({"SceneMean": means.mean(), "Low95": low, "High95": high, "SceneCount": len(means)})


def energy_tables(channels):
    patch = channels.groupby(["ID", "SourceID", "SceneID"], as_index=False)[["MSE", "CenteredMSE", "DCEnergy"]].mean()
    patch["DCShare"] = patch.DCEnergy / patch.MSE
    rows = []
    levels = {"patch": "ID", "source": "SourceID", "scene": "SceneID", "all": "All"}
    for name, field in levels.items():
        for label, d in patch.assign(All="Development").groupby(field, sort=False):
            rows.append({"Level": name, "Group": label, "Patches": len(d), "MeanMSE": d.MSE.mean(),
                         "MeanCenteredMSE": d.CenteredMSE.mean(), "MeanDCEnergy": d.DCEnergy.mean(),
                         "MeanPatchDCShare": d.DCShare.mean(), "PooledDCShare": d.DCEnergy.sum() / d.MSE.sum(),
                         "MedianPatchDCShare": d.DCShare.median(), "MinPatchDCShare": d.DCShare.min(),
                         "MaxPatchDCShare": d.DCShare.max()})
    return patch, pd.DataFrame(rows)


def bench_summary(d, stage):
    rows = []
    for name, data in d.groupby("Algorithm", sort=False):
        gain = data.DeltaPSNR
        rows.append({"Stage": stage, "Algorithm":name, "Patches":len(data), "Sources":data.SourceID.nunique(),
                     "PSNR":data.PSNR.mean(), "SSIM":data.SSIM.mean(),
                     "MeanDeltaPSNR":gain.mean(), "MedianDeltaPSNR":gain.median(),
                     "MeanDeltaSSIM":data.DeltaSSIM.mean(),
                     "ImprovedPct":100*(gain>.1).mean(),"DegradedPct":100*(gain<-.1).mean(),
                     "SeverePct":100*(gain<-.5).mean(), "MedianRuntime_s":data.Runtime_s.median(),
                     "P95Runtime_s":data.Runtime_s.quantile(.95),
                     "MeanCenteredMSE":data.CenteredMSE.mean(),"MeanGradientRMSE":data.GradientRMSE.mean(),
                     "MeanChromaRMSE":data.ChromaRMSE.mean(),"HighFrequencyRatio":data.HighFrequencyRatio.mean(),
                     **scene_interval(data,"DeltaPSNR").to_dict()})
    return pd.DataFrame(rows)


def main():
    diag = pd.read_csv(OUT / "photometric_residual_analysis.csv")
    channels = pd.read_csv(OUT / "photometric_residual_channels.csv")
    oracle = pd.read_csv(OUT / "photometric_oracle_per_patch.csv")
    assert len(diag) == 40 and len(channels) == 120 and len(oracle) == 600
    assert not oracle.duplicated(["ID", "Algorithm"]).any()
    assert channels.ClosureError.max() < 1e-12
    patch, energy = energy_tables(channels)
    energy.to_csv(OUT / "residual_energy_decomposition.csv", index=False)
    scene = energy.query("Level=='all'").iloc[0]
    o = oracle.groupby("Algorithm", sort=False).mean(numeric_only=True)
    for name, data in oracle.groupby("Algorithm",sort=False):
        for col, val in scene_interval(data,"InnerDeltaPSNR").items():
            o.loc[name,col]=val
    o.to_csv(OUT / "photometric_oracle_summary.csv")
    align = diag[["ID","SourceID","SceneID","dx","dy","GradientObjectiveBefore","GradientObjectiveAfter"]].copy()
    align["MagnitudePx"] = np.hypot(align.dx,align.dy)
    align["AtBound"] = (align[["dx","dy"]].abs()==3).any(axis=1)
    align = align.merge(oracle.pivot(index="ID",columns="Algorithm",values="InnerDeltaPSNR")[
        ["O5_Translation","O6_Color_Translation","ShiftRoundtrip"]],left_on="ID",right_index=True)
    align.to_csv(OUT / "alignment_diagnostics.csv",index=False)
    transfer = pd.read_csv(OUT / "photometric_transfer_diagnostics.csv")
    assert len(transfer) == 40
    wide = oracle.pivot(index=["SceneID","ID"],columns="Algorithm",values="InnerDeltaPSNR").reset_index()
    margins=[]
    for left,right in [("O2_Affine","O1_Offset"),("O6_Color_Translation","O3_Color"),
                       ("O8_Color_Amplification","O7_Color_Attenuation"),("O9_Color_Phase30","O8_Color_Amplification")]:
        wide["Difference"]=wide[left]-wide[right]
        margins.append({"Left":left,"Right":right,"PatchMean":wide.Difference.mean(),
                        **scene_interval(wide,"Difference").to_dict()})
    pd.DataFrame(margins).to_csv(OUT / "oracle_marginal_effects.csv",index=False)
    sensitivity = pd.read_csv(OUT / "metric_sensitivity.csv")
    keep_metrics = ["PSNR","SSIM","CenteredMSE","CenteredPSNR","GradientRMSE","ChromaRMSE",
                    "InnerPSNR","AlignedPSNR","AlignedSSIM","HighFrequencyRatio","HighFrequencyRMSE"]
    m = sensitivity.groupby("Algorithm",sort=False)[keep_metrics].mean()
    m.to_csv(OUT / "metric_sensitivity_summary.csv")

    decision = json.loads((OUT / "frozen_v8_candidate.json").read_text())
    history = pd.read_csv(OUT / "optimization_history.csv")
    dev = pd.read_csv(OUT / "development_metrics.csv")
    assert len(history) == decision["CandidateCount"]
    assert len(dev)==40*(3+len(history))
    benches = [bench_summary(dev,"development")]
    if decision["ValidationGate"]:
        val = pd.read_csv(OUT / "validation_metrics.csv")
        assert len(val)==244*4
        benches.append(bench_summary(val,"validation_frozen"))
    summary = pd.concat(benches)
    summary.to_csv(OUT / "algorithm_summary.csv", index=False)
    h = history.set_index("Algorithm")
    pick = history[history.Selected.astype(bool)].iloc[0]
    best = history.sort_values("MeanDeltaPSNR",ascending=False).iloc[0]
    baseline = summary.query("Stage == 'development' and Algorithm == 'V7_B'").iloc[0]
    o5=o.loc["O5_Translation"]; o6=o.loc["O6_Color_Translation"]
    o3=o.loc["O3_Color"]; o7=o.loc["O7_Color_Attenuation"]; o8=o.loc["O8_Color_Amplification"]
    gain = pd.read_csv(OUT / "real_gain_diagnostics.csv")
    control = pd.read_csv(OUT / "spectral_controls.csv")
    gains = gain.groupby("Algorithm",sort=False)[["PeakGain","MeanPositiveGain","RelativeBoostEnergy"]].mean()
    gains.to_csv(OUT / "real_gain_summary.csv")
    raw = m.loc["Identity"]
    v7 = m.loc["V7_Final"]
    quant = patch.DCShare.quantile([.25,.5,.75])
    score_interval = summary[summary.Algorithm==pick.Algorithm].iloc[0]
    oracle_lines = "\n".join(
        f"| {name} | {f(r.InnerPSNR,3)} | {f(r.InnerDeltaPSNR,3,True)} | {f(r.InnerDeltaSSIM,4,True)} "
        f"| {f(r.InnerMSE,6)} | {f(r.InnerMAE,5)} | {f(100*r.SpectrumDC,1)} |"
        for name,r in o.iterrows()
    )
    pilot_lines = "\n".join(
        f"| {r.Algorithm} | {f(r.MeanDeltaPSNR,4,True)} | {f(r.MeanDeltaSSIM,5,True)} | "
        f"{f(r.ImprovedPct,1)} | {f(r.DegradedPct,1)} | {f(r.MedianRuntime_s,3)} |"
        for r in summary.query("Stage=='development'").itertuples()
    )
    moved = int(align.AtBound.sum())
    if decision["ValidationGate"]:
        final = benches[-1].query("Algorithm == @pick.Algorithm").iloc[0]
        validation = f"Dondurulan aday 244 validation patch'inde {f(final.MeanDeltaPSNR,4,True)} dB ve {f(final.MeanDeltaSSIM,5,True)} SSIM verdi. Konfigürasyon bu ölçüme göre güncellenmedi."
    else:
        validation = "Önceden belirlenen development geçiş eşiği karşılanmadı. Kilitli validation ve bağımsız final test bu turda çalıştırılmadı."
    computed_tests = re_test(OUT / "unit_test_summary.txt")
    report=f"""# MoireLab V8 araştırma raporu

**Sabit RGB seviye farkı residualın en büyük ölçülen bileşeni. Referanslı oracle kazanımları kör pilotun çok üzerinde.** Aynı 10 development kaynağı ve 40 sabit FHDMi patch'inde RGB kanal ofset oracle'ı {f(o.loc['O1_Offset'].InnerDeltaPSNR,2,True)} dB, gain ve ofset oracle'ı {f(o.loc['O2_Affine'].InnerDeltaPSNR,2,True)} dB, sınırlı öteleme {f(o5.InnerDeltaPSNR,2,True)} dB kazandı. Kör pilotun seçim skoru birincisi **{pick.Algorithm}**, orijinal referansta **{f(pick.MeanDeltaPSNR,4,True)} dB ve {f(pick.MeanDeltaSSIM,5,True)} SSIM** verdi. {validation}

## 1. Residual bütçesi

V7'nin önceki %70,95 sayısı 40 patch'te DC paylarının aritmetik ortalaması. Yeniden ölçüm **%{f(100*scene.MeanPatchDCShare,2)}**. Aynı patch'lerin MSE enerjilerini önce biriktirince DC payı **%{f(100*scene.PooledDCShare,2)}**. Patch medyanı **%{f(100*quant.loc[.5],2)}**, çeyrekler **%{f(100*quant.loc[.25],2)}–%{f(100*quant.loc[.75],2)}**, uçlar **%{f(100*patch.DCShare.min(),2)}–%{f(100*patch.DCShare.max(),2)}**. Kaynak ve sahne oranları ayrı birimlerde raporlandı. 120 kanal hesabında MSE, ortalama kare artı popülasyon varyansına kapandı. En büyük mutlak kapanış hatası {channels.ClosureError.max():.2e}.

R/G/B gain medyanları {f(diag.GainR.median(),3)}, {f(diag.GainG.median(),3)}, {f(diag.GainB.median(),3)}. Fit edilmiş ortak gamma medyanı {f(diag.Gamma.median(),3)}. O2 PSNR ve O3 SSIM ölçümünde daha yüksek. O3, kimliğe doğru regülarize edilmiş ortak renk dönüşümü. Residual spektrumunun DC dışındaki en güçlü 16 bininin ortalama payı %{f(100*diag.SpectrumTop16AC.mean(),2)}. Bu yoğunluk ölçüsü tek başına moiré etiketi vermez. O3 sonrası tam-çerçeve residual enerjinin %{f(100*o3.SpectrumBelow0015,2)}'si DC hariç 0,015 çevrim/piksel altında kalıyor. Çok düşük frekansta desen, pozlama ve sahne içeriği birlikte bulunabilir. [Patch fotometri](photometric_residual_analysis.csv) · [Kanal tablosu](photometric_residual_channels.csv) · [Kaynak ve sahne enerji tablosu](residual_energy_decomposition.csv)

## 2. Fotometrik ve geometrik kapasite

Aşağıdaki uzamsal metriklerin tümü aynı 246×246 iç alanda. DC payı ve spektral bantlar tam 256×256 patch üzerinden. O1–O9 referansla fit edilir ve kör benchmark sıralamasına girmez.

| Deney | PSNR | ΔPSNR dB | ΔSSIM | MSE | MAE | DC % |
|---|---:|---:|---:|---:|---:|---:|
{oracle_lines}

Sınırlı geometrik fit büyüklüğü medyan {f(align.MagnitudePx.median(),3)} piksel. {moved}/40 patch'te bir eksen ±3 sınırına ulaştı. Bu noktalarda gerçek ötelemenin büyüklüğü belirlenmedi. Renk düzeltmesinden sonra hizalama marjı O6−O3 yaklaşık {f(o6.InnerDeltaPSNR-o3.InnerDeltaPSNR,3,True)} dB. Ters yönlü ikinci interpolasyon kontrolü {f(o.loc['ShiftRoundtrip'].InnerDeltaPSNR,3,True)} dB verdi. O8−O7 marjı **{f(o8.InnerDeltaPSNR-o7.InnerDeltaPSNR,3,True)} dB**. O9−O8 faz marjı **{f(o.loc['O9_Color_Phase30'].InnerDeltaPSNR-o8.InnerDeltaPSNR,3,True)} dB**. Faz düzeltmesi yerel geometrik farkları ve gerçek doku fazını da telafi edebilir. Sınırsız kompleks maske sıfır olmayan binlerde referansı doğrudan yeniden üretir. [Oracle patch metrikleri](photometric_oracle_per_patch.csv) · [Oracle ortalamaları](photometric_oracle_summary.csv) · [Hizalama](alignment_diagnostics.csv)

Ayrı bir tanı kontrolünde aynı kaynağın diğer üç crop'undan fit edilen ofset, tutulmuş crop'ta {f(transfer.HeldCropOffsetDeltaPSNR.mean(),3,True)} dB, affine gain/ofset ise {f(transfer.HeldCropAffineDeltaPSNR.mean(),3,True)} dB verdi. En kötü affine aktarımı {f(transfer.HeldCropAffineDeltaPSNR.min(),3,True)} dB. Kaynak içinde tekrarlanabilen bir fotometrik bileşen var. Crop'a bağlı sapmalar da yüksek. Transfer için temiz eşler kullanıldığı için bu değerler kör performans değildir. [Tutulmuş crop kalibrasyon kontrolü](photometric_transfer_diagnostics.csv) · [Eşli oracle marjları](oracle_marginal_effects.csv)

## 3. Metrik duyarlılığı

Identity için orijinal PSNR {f(raw.PSNR,3)} dB, merkezlenmiş PSNR {f(raw.CenteredPSNR,3)} dB. Sabit renk farkı çıkarılınca hata ölçeği değişir. V7 Final'in identity karşısında raw ΔPSNR'si {f(v7.PSNR-raw.PSNR,4,True)} dB, merkezli farkı {f(v7.CenteredPSNR-raw.CenteredPSNR,4,True)} dB. Aynı öteleme bütün adaylara uygulanınca iç alan PSNR farkı {f(v7.AlignedPSNR-raw.AlignedPSNR,4,True)} dB. Bu öteleme her restorasyon için tekrar optimize edilmedi. Gradyan alanı ofseti yok sayar ve küçük faz/kayıt hatasına duyarlı kalır. Kroma RMSE kanal renk ayrımını, yüksek frekans norm oranı korunumu ölçer. Uzamsal ayrıntıyı fazla keskinleştirmek de norm oranını artırabilir. Ham benchmark girdisi ve referansları değiştirilmedi. [Patch metrik duyarlılığı](metric_sensitivity.csv) · [Özet](metric_sensitivity_summary.csv)

## 4. Kör V8 pilotu

{decision['CandidateCount']} controlled konfigürasyon aynı development crop'larında ölçüldü. Orijinal referans metrikleri kullanıldı. En yüksek patch ortalaması {best.Algorithm} ile {f(best.MeanDeltaPSNR,4,True)} dB. Seçim skoru birincisi {pick.Algorithm}. Aynı pilotta V7-B {f(baseline.MeanDeltaPSNR,4,True)} dB. Seçilen V8'in aynı sahneler üzerindeki eşli bootstrap aralığı [{f(score_interval.Low95,4,True)}, {f(score_interval.High95,4,True)}] dB. Bu aralık development üzerinde model seçimine maruz kaldı ve keşif niteliğinde. {validation}

| Konfigürasyon | ΔPSNR dB | ΔSSIM | İyileşen % | Gerileyen % | Medyan s |
|---|---:|---:|---:|---:|---:|
{pilot_lines}

Aynı B penceresinde cap=1 ile {f(h.loc['B_cap1'].MeanDeltaPSNR,5,True)} dB, cap=2 ile {f(h.loc['B_cap2'].MeanDeltaPSNR,5,True)} dB. Kör güçlendirme bu eşli kontrolde PSNR artışı sağlamadı. C'nin tam ayarı {f(h.loc['C_full'].MeanDeltaPSNR,4,True)} dB, Haar kapalı varyantı {f(h.loc['C_no_haar'].MeanDeltaPSNR,4,True)} dB, yalnız luminance varyantı {f(h.loc['C_no_chroma'].MeanDeltaPSNR,4,True)} dB. Bu pilot, Haar eklemenin ve luminance'a yüklenmenin katkısını doğrulamadı. Yerel B maskeleri için DC, eşlenik simetri, kazanç sınırı ve AC düzeltme enerjisi test edildi. Kör B cap=2 maskelerinin örnek kroma bloklarında ortalama tepe kazancı {f(gains.loc['B_cap2'].PeakGain,5)}, ortalama pozitif AC düzeltme enerji norm oranı %{f(100*gains.loc['B_cap2'].RelativeBoostEnergy,4)}. Bu fark oracle O8'in kullandığı +kazanç alanının ne kadarını kör yöntemin kullanabildiğini gösterir. Keskin adım kontrolünde spektral düzeltme tepe sapması {f(control.query("Control=='Step'").MaxDeviation.max(),6)}, beyaz gürültü standart sapma oranı en çok {f(control.query("Control=='WhiteNoise'").StdRatio.max(),6)}. [Optimizasyon](optimization_history.csv) · [Kör algoritma özeti](algorithm_summary.csv) · [Gerçek maske ölçümleri](real_gain_diagnostics.csv) · [Spektral kontroller](spectral_controls.csv)

## 5. Model önerileri ve tekrar üretim

Kanal ofseti ve ton cevabı için bağımsız capture kalibrasyonu yapılmalı. Sınırlı faz deneyi, geometrik olarak doğrulanmış bir alt kümede aynı amplifikasyon sınırıyla tekrarlanabilir. Bu iki kontrol, M2 V3/V4 ve M3 V4/V5'in neyi öğrenebileceğini değerlendirmek için gerekli. M2 V2 daha küçük bir sabit tavan kıyası olarak tasarlandı. [AI denklemleri ve ablation planı](ai_architecture_recommendations.md) · [V8 matematiksel model](v8_mathematical_model.md)

{computed_tests}. Proje kökünde MATLAB `setup; reproduce_v8` ve `.venv/bin/python matlab/classical/v8/summarize_v8.py`. Tamamlanan kör deneyler patch düzeyinde checkpoint edilir. V7 veri protokolü doğrudan yeniden kullanıldı. [Development manifesti](development_manifest.csv) · [Dondurulmuş karar](frozen_v8_candidate.json) · [Testler](unit_test_summary.txt) · [Önceki deney bütünlüğü](prior_integrity.txt) · [V7 hash kontrolü](v7_integrity.txt)
"""
    (OUT / "final_v8_report.md").write_text(report,encoding="utf-8")
    print(summary[["Stage","Algorithm","MeanDeltaPSNR","MeanDeltaSSIM","DegradedPct"]].to_string(index=False))


def re_test(file):
    lines = file.read_text().splitlines()
    return ", ".join(line.rstrip(".") for line in lines if line.startswith(("Existing:", "V7:", "V8:")))


if __name__ == "__main__":
    main()
