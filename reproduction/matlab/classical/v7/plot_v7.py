"""Generate the V7 validation figures from archived CSV outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "outputs" / "classical_v7"
VIS = OUT / "visualizations"


def score_plot():
    intervals = pd.read_csv(OUT / "validation/bootstrap_confidence_intervals.csv")
    real = pd.read_csv(OUT / "validation/algorithm_summary.csv").query("Stage == 'real_validation'")
    ci = intervals.query("Metric == 'OutputPSNR' and Reference == 'Identity' and Cohort == 'all_validation'")
    d = real.merge(ci[["Algorithm", "Low95", "High95", "Mean"]], on="Algorithm")
    y = np.arange(len(d))
    fig, (quality, effects) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    quality.errorbar(d.Mean, y, xerr=np.array([d.Mean - d.Low95, d.High95 - d.Mean]),
                     fmt="o", color="#1a6782", capsize=3, markersize=5)
    quality.axvline(0, color=".35", linewidth=.8)
    quality.axvline(.5, color="#a75434", linewidth=1, linestyle="--")
    quality.set(yticks=y, yticklabels=d.Algorithm.str.replace("_", " "), xlabel="ΔPSNR (dB)",
                title="Scene-weighted mean and 95% interval")
    quality.invert_yaxis()
    effects.barh(y - .15, d.ImprovedPct, .27, label="Improved", color="#1a6782")
    effects.barh(y + .15, d.DegradedPct, .27, label="Regressed", color="#aa5c42")
    effects.set(xlabel="Patch share (%)", title="±0.1 dB threshold")
    effects.legend(loc="best", frameon=False)
    fig.savefig(VIS / "real_validation.png", dpi=170)
    plt.close(fig)


def oracle_plot():
    oracle = pd.read_csv(OUT / "oracle_analysis/oracle_analysis.csv")
    series = [a.DeltaPSNR.values for _, a in oracle.groupby("Algorithm", sort=False)]
    labels = ["Identity", "Fast V1", "Global V6", "Oracle [0,1]", "Oracle [0,4]"]
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    ax.boxplot(series, tick_labels=labels, showmeans=True)
    ax.axhline(0, color=".4", linewidth=.8)
    ax.set(ylabel="ΔPSNR (dB)", title="FHDMi development · 40 patch")
    fig.savefig(VIS / "oracle_capacity.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    oracle_plot()
    score_plot()
