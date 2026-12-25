"""Evaluate the Phase 2 frozen profiles on the held-out Synthetic V3 split."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from config import PROJECT_ROOT
from device import get_device
from evaluate import OUTPUT, evaluate
from phase2_validation import source_bootstrap

PROFILES = {
    "M2 Final": "selected_lightweight_model.json",
    "M3 V2 Frozen": "selected_hybrid_model.json",
}


def verified_checkpoints():
    directory = OUTPUT / "phase2/final"
    paths, provenance = {}, {}
    for label, filename in PROFILES.items():
        profile_path = directory / filename
        profile = json.loads(profile_path.read_text())
        checkpoint_path = PROJECT_ROOT / profile["checkpoint_path"]
        with checkpoint_path.open("rb") as handle:
            sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        if sha256 != profile["checkpoint_sha256"]:
            raise ValueError(f"Frozen checkpoint hash differs: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (checkpoint["model_name"], checkpoint["epoch"]) != (profile["model_name"], profile["best_epoch"]):
            raise ValueError(f"Frozen checkpoint identity differs: {checkpoint_path}")
        for key, value in profile["architecture"].items():
            if key == "global_correction_gamma":
                expected = 1.0 if profile["model_name"] == "m3_v2" else None
                if value != expected:
                    raise ValueError(f"Evaluator requires the original correction scale: {profile_path}")
            elif checkpoint["config"].get(key) != value:
                raise ValueError(f"Frozen architecture setting differs: {key}")
        paths[label] = checkpoint_path
        provenance[label] = {
            "profile": str(profile_path.relative_to(PROJECT_ROOT)),
            "profile_sha256": hashlib.sha256(profile_path.read_bytes()).hexdigest(),
            "checkpoint": profile["checkpoint_path"], "sha256": sha256,
            "epoch": checkpoint["epoch"],
        }
    return paths, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=OUTPUT / "synthetic_test")
    args = parser.parse_args()
    paths, provenance = verified_checkpoints()
    frame, metadata = evaluate(paths, args.output, get_device(args.device), split="test")
    if metadata["test_pairs"] != 240 or frame.groupby("model").size().to_dict() != {
        label: 240 for label in ("Identity", *PROFILES)
    } or frame.duplicated(["model", "id"]).any() or frame.groupby("id").model.nunique().ne(3).any():
        raise ValueError("Expected three evaluations of each of the 240 held-out pairs.")
    hybrid = frame[frame.model.eq("M3 V2 Frozen")]
    counts = hybrid.groupby("source_id").size()
    if len(counts) != 10 or not counts.eq(24).all():
        raise ValueError("Expected ten independent test sources with 24 variants each.")
    source = hybrid.groupby("source_id").agg(
        psnr_gain_db=("hybrid_gain_over_m2", "mean"),
        ssim_gain=("hybrid_ssim_gain_over_m2", "mean"),
        degradation_rate=("m2_degraded", "mean"),
    )
    source.to_csv(args.output / "paired_source_comparison.csv")
    intervals = pd.DataFrame([
        {"metric": column, **source_bootstrap(source[column].to_numpy())}
        for column in ("psnr_gain_db", "ssim_gain")
    ])
    intervals.to_csv(args.output / "bootstrap_confidence_intervals.csv", index=False)
    psnr = intervals.iloc[0]
    summary = pd.read_csv(args.output / "model_summary.csv")
    table = "\n".join(
        f"| {row.model} | {row.psnr:.4f} | {row.ssim:.5f} | {row.mae:.6f} | {row.mse:.7f} |"
        for row in summary.itertuples()
    )
    (args.output / "synthetic_test_report.md").write_text(f"""# Synthetic V3 independent test evaluation

240 image pairs, 10 independent sources and 24 degradations per source. Run device `{metadata['device']}`. The degraded input, the frozen M2 and the seed-2026 M3 V2 were evaluated on the same images. The checkpoint hashes and architecture settings matched the frozen profiles. Model selection had been completed at the validation stage.

| Model | Mean PSNR (dB) | SSIM | MAE | MSE |
|---|---:|---:|---:|---:|
{table}

The mean PSNR difference of the hybrid over M2 is **{psnr['mean']:+.4f} dB**. The 95% interval of a 10,000-repeat bootstrap that resamples sources as blocks is **[{psnr['ci_2_5']:+.4f}, {psnr['ci_97_5']:+.4f}] dB**. The mean difference is positive for {int((source.psnr_gain_db > 0).sum())}/10 sources. The number of samples where the hybrid falls more than 0.1 dB behind M2 on the same image is **{int(hybrid.m2_degraded.sum())}/240**.

[Model summary](model_summary.csv) · [Per-image data](per_image_metrics.csv) · [Moiré types](moire_type_summary.csv) · [Severity groups](severity_summary.csv) · [Source differences](paired_source_comparison.csv) · [Confidence intervals](bootstrap_confidence_intervals.csv) · [Frozen profile record](frozen_profiles.json).

This measurement is for synthetic degradations. Performance on real camera and screen captures must be measured on separate data.
""")
    if verified_checkpoints()[1] != provenance:
        raise ValueError("Frozen files changed during evaluation.")
    (args.output / "frozen_profiles.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
