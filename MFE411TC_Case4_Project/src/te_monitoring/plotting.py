"""Report-ready figures for the PCA/DPCA comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .monitoring import ScoreResult, ThresholdResult


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.alpha": 0.22,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    }
)


COLORS = {
    "pca": "#185FA5",
    "dpca": "#0F6E56",
    "t2": "#185FA5",
    "q": "#0F6E56",
    "alarm": "#A32D2D",
    "onset": "#5F5E5A",
}


def _finish(fig: plt.Figure, path: Path) -> None:
    """Create the output folder, save a tight high-resolution figure, and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_fdr(metrics: pd.DataFrame, path: Path) -> None:
    """Plot per-fault T-squared, Q, and combined detection rates."""
    labels = [f"IDV({int(value)})" for value in metrics["fault_id"]]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(x - width, metrics["fdr_t2"], width, label="T$^2$ only", color=COLORS["t2"])
    ax.bar(x, metrics["fdr_q"], width, label="Q only", color=COLORS["q"])
    ax.bar(x + width, metrics["fdr"], width, label="T$^2$ or Q", color=COLORS["alarm"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Fault detection rate (FDR)")
    ax.set_title("PCA baseline: detection rate per fault")
    ax.legend(loc="lower left", fontsize=8)
    for index, row in metrics.iterrows():
        delay = row["delay_samples"]
        text = f"delay {int(delay)}" if pd.notna(delay) else "not detected"
        ax.text(index, min(1.03, float(row["fdr"]) + 0.03), text, ha="center", fontsize=8)
    _finish(fig, path)


def plot_model_comparison(
    comparison: pd.DataFrame,
    path: Path,
    baseline_label: str,
    improved_label: str,
) -> None:
    """Compare combined FDR and detection delay for two labelled protocols."""
    labels = [f"IDV({int(value)})" for value in comparison["fault_id"]]
    x = np.arange(len(comparison))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2))

    axes[0].bar(
        x - width / 2,
        comparison["fdr_baseline"],
        width,
        label=baseline_label,
        color=COLORS["pca"],
    )
    axes[0].bar(
        x + width / 2,
        comparison["fdr_improved"],
        width,
        label=improved_label,
        color=COLORS["dpca"],
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Combined FDR")
    axes[0].set_title("Detection rate")
    axes[0].legend(fontsize=8)

    delay_baseline = comparison["delay_baseline"].fillna(0).to_numpy(dtype=float)
    delay_improved = comparison["delay_improved"].fillna(0).to_numpy(dtype=float)
    axes[1].bar(x - width / 2, delay_baseline, width, label=baseline_label, color=COLORS["pca"])
    axes[1].bar(x + width / 2, delay_improved, width, label=improved_label, color=COLORS["dpca"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Detection delay (samples)")
    axes[1].set_title("First-alarm delay")
    axes[1].legend(fontsize=8)
    for index, row in comparison.iterrows():
        if pd.isna(row["delay_baseline"]):
            axes[1].text(index - width / 2, 0.15, "n.d.", ha="center", fontsize=7)
        if pd.isna(row["delay_improved"]):
            axes[1].text(index + width / 2, 0.15, "n.d.", ha="center", fontsize=7)

    fig.suptitle(f"{baseline_label} versus {improved_label}", fontsize=11)
    _finish(fig, path)


def plot_monitoring_curves(
    pca_scores: ScoreResult,
    dpca_scores: ScoreResult,
    pca_thresholds: ThresholdResult,
    dpca_thresholds: ThresholdResult,
    fault_id: int,
    onset: int,
    path: Path,
    baseline_label: str = "PCA",
    improved_label: str = "DPCA",
) -> None:
    """Plot PCA and DPCA monitoring statistics for one fault."""
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), sharex=True)
    panels = [
        (axes[0, 0], pca_scores, "t2", pca_thresholds.t2_threshold, f"{baseline_label}: T$^2$"),
        (axes[0, 1], dpca_scores, "t2", dpca_thresholds.t2_threshold, f"{improved_label}: T$^2$"),
        (axes[1, 0], pca_scores, "q", pca_thresholds.q_threshold, f"{baseline_label}: Q"),
        (axes[1, 1], dpca_scores, "q", dpca_thresholds.q_threshold, f"{improved_label}: Q"),
    ]
    for axis, result, statistic, threshold, title in panels:
        color = COLORS[statistic]
        scores = result.scores
        axis.plot(scores["original_index"], scores[statistic], color=color, linewidth=0.9)
        axis.axhline(threshold, color=COLORS["alarm"], linestyle="--", linewidth=1.1)
        axis.axvline(onset, color=COLORS["onset"], linestyle=":", linewidth=1.2)
        axis.set_title(title, fontsize=9)
        axis.set_ylabel("score")
    for axis in axes[1, :]:
        axis.set_xlabel("Sample index")
    fig.suptitle(f"Monitoring curves for IDV({fault_id})", fontsize=11)
    _finish(fig, path)


def plot_peak_contributions(
    result: ScoreResult,
    fault_id: int,
    model_name: str,
    onset: int,
    path: Path,
    top_n: int = 15,
) -> None:
    """Plot variables with the largest residual contribution at peak Q."""
    # Restrict the search to the fault region, then locate the sample with the
    # largest Q value and rank the aggregated residual contributions there.
    fault_rows = result.scores["original_index"] >= onset
    fault_scores = result.scores.loc[fault_rows].reset_index(drop=True)
    fault_contrib = result.contributions.loc[fault_rows].reset_index(drop=True)
    peak_position = int(fault_scores["q"].to_numpy().argmax())
    values = fault_contrib.drop(columns="original_index").iloc[peak_position]
    values = values.sort_values(ascending=False).head(top_n)

    fig, axis = plt.subplots(figsize=(7.4, 5.2))
    axis.barh(values.index[::-1], values.to_numpy()[::-1], color=COLORS["pca"])
    axis.set_xlabel("Squared residual contribution to Q")
    axis.set_title(
        f"{model_name}: top variables at peak Q for IDV({fault_id})",
        fontsize=10,
    )
    _finish(fig, path)


def plot_ablation(
    summary: pd.DataFrame,
    details: pd.DataFrame,
    path: Path,
) -> None:
    """Show the 2x2 ablation on the difficult fault and on false alarms."""
    # IDV(5) is shown separately because its response dominates the aggregate.
    idv5 = details.loc[details["fault_id"] == 5].set_index("configuration")
    fdr_idv5 = idv5.loc[summary["configuration"], "fdr"].to_numpy()
    colours = [COLORS["dpca"] if lag > 0 else COLORS["pca"] for lag in summary["lag"]]
    x = np.arange(len(summary))

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.2))
    axes[0].bar(x, fdr_idv5, color=colours, width=0.65)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("IDV(5) combined FDR")
    axes[0].set_title("Detection of the control-compensated fault")

    axes[1].bar(x, summary["mean_far"], color=colours, width=0.65)
    axes[1].set_ylabel("Mean pre-onset FAR")
    axes[1].set_title("False-alarm cost")
    for axis in axes:
        axis.set_xticks(x)
        axis.set_xticklabels(summary["configuration"], rotation=15, ha="right", fontsize=8)
    fig.suptitle("Isolated effects of variance retention and time lag", fontsize=11)
    _finish(fig, path)


def plot_lag_sensitivity(
    summary: pd.DataFrame,
    path: Path,
    variance_threshold: float,
) -> None:
    """Plot aggregate FDR and mean delay as the lag length changes."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    axes[0].plot(summary["lag"], summary["mean_fdr"], marker="o", color=COLORS["dpca"])
    axes[0].set_xlabel("Number of lags")
    axes[0].set_ylabel("Mean combined FDR")
    axes[0].set_title("Detection rate versus lag")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xticks(summary["lag"])

    axes[1].plot(
        summary["lag"],
        summary["mean_delay_samples_detected"],
        marker="o",
        color=COLORS["pca"],
    )
    axes[1].set_xlabel("Number of lags")
    axes[1].set_ylabel("Mean delay (samples)")
    axes[1].set_title("Delay versus lag")
    axes[1].set_xticks(summary["lag"])
    fig.suptitle(f"Lag sensitivity at {variance_threshold:.1%} retained variance", fontsize=11)
    _finish(fig, path)


def plot_variance_sensitivity(
    summary: pd.DataFrame,
    details: pd.DataFrame,
    path: Path,
    lag: int,
) -> None:
    """Plot the difficult fault and false alarms against retained variance."""
    idv5 = details.loc[details["fault_id"] == 5].set_index("variance_threshold")
    fdr_idv5 = idv5.loc[summary["variance_threshold"], "fdr"].to_numpy()
    percent = summary["variance_threshold"].to_numpy() * 100.0
    positions = np.arange(len(summary))
    tick_labels = [f"{value:g}%" for value in percent]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    axes[0].plot(positions, fdr_idv5, marker="o", color=COLORS["dpca"])
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("IDV(5) combined FDR")
    axes[0].set_title("Detection versus retained variance")

    axes[1].plot(positions, summary["mean_far"], marker="o", color=COLORS["pca"])
    axes[1].set_ylabel("Mean pre-onset FAR")
    axes[1].set_title("False alarms versus retained variance")
    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels(tick_labels)
        axis.set_xlabel("Normal-training variance retained")
    method = "PCA" if lag == 0 else f"DPCA-{lag}"
    fig.suptitle(f"Variance sensitivity of {method}", fontsize=11)
    _finish(fig, path)
