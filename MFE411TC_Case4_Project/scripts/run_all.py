#!/usr/bin/env python3
"""Run the audited PCA/DPCA protocol, selection, ablation, and figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from te_monitoring.config import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    ExperimentConfig,
)
from te_monitoring.data import audit_dataset  # noqa: E402
from te_monitoring.experiments import (  # noqa: E402
    aggregate_metrics,
    build_comparison,
    load_dataset_bundle,
    run_candidate_selection,
    run_protocol,
    run_sensitivity_lag,
    run_sensitivity_quantile,
    run_sensitivity_variance,
    summarise_configurations,
)
from te_monitoring.plotting import (  # noqa: E402
    plot_ablation,
    plot_baseline_fdr,
    plot_lag_sensitivity,
    plot_model_comparison,
    plot_monitoring_curves,
    plot_peak_contributions,
    plot_variance_sensitivity,
)


def parse_args() -> argparse.Namespace:
    """Parse config, data, and output paths from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def config_label(lags: int, variance_threshold: float) -> str:
    """Return a compact label used in tables, figures, and the report."""
    method = "PCA" if lags == 0 else f"DPCA-{lags}"
    percentage = f"{variance_threshold * 100:.1f}".rstrip("0").rstrip(".")
    return f"{method}-{percentage}%"


def json_default(value: object) -> object:
    """Convert pandas/numpy scalar values to JSON-compatible Python values."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def reproduction_check(baseline) -> dict[str, object]:
    """Compare the 95% PCA run with reference values in the course pack."""
    idv4 = baseline.metrics.loc[baseline.metrics["fault_id"] == 4].iloc[0]
    checks = {
        "n_components_36": baseline.monitor.n_components == 36,
        "t2_threshold_close": abs(baseline.thresholds.t2_threshold - 70.8250) < 0.05,
        "q_threshold_close": abs(baseline.thresholds.q_threshold - 12.2581) < 0.05,
        "idv4_far_close": abs(float(idv4["far"]) - 0.0250) < 1e-9,
        "idv4_fdr_close": abs(float(idv4["fdr"]) - 0.9988) < 0.001,
        "idv4_delay_one": int(idv4["delay_samples"]) == 1,
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "actual": {
            "n_components": baseline.monitor.n_components,
            "t2_threshold": baseline.thresholds.t2_threshold,
            "q_threshold": baseline.thresholds.q_threshold,
            "calibration_far": baseline.thresholds.calibration_far,
            "idv4_far": float(idv4["far"]),
            "idv4_fdr": float(idv4["fdr"]),
            "idv4_delay": int(idv4["delay_samples"]),
        },
    }


def write_summary(
    path: Path,
    config: ExperimentConfig,
    audit_summary: dict[str, object],
    baseline,
    improved,
    baseline_label: str,
    improved_label: str,
    comparison: pd.DataFrame,
    selected: pd.Series,
    ablation_summary: pd.DataFrame,
    lag_summary: pd.DataFrame,
    variance_summary: pd.DataFrame,
    quantile_summary: pd.DataFrame,
    check: dict[str, object],
) -> None:
    """Write a concise, reproducible audit of the experiment outputs."""
    base_agg = aggregate_metrics(baseline.metrics)
    improved_agg = aggregate_metrics(improved.metrics)
    idv5_base = baseline.metrics.loc[baseline.metrics["fault_id"] == 5].iloc[0]
    idv5_improved = improved.metrics.loc[improved.metrics["fault_id"] == 5].iloc[0]
    improved_faults = comparison.loc[comparison["fdr_delta"] > 0, "fault_id"].tolist()
    worsened_faults = comparison.loc[comparison["fdr_delta"] < 0, "fault_id"].tolist()
    selected_lag = int(selected["lag"])
    selected_variance = float(selected["variance_threshold"])
    variance_label = config_label(0, selected_variance)
    lag_label = config_label(selected_lag, config.variance_threshold)
    variance_row = ablation_summary.loc[
        ablation_summary["configuration"] == variance_label
    ].iloc[0]
    lag_row = ablation_summary.loc[ablation_summary["configuration"] == lag_label].iloc[0]
    selected_row = ablation_summary.loc[
        ablation_summary["configuration"] == improved_label
    ].iloc[0]
    lines = [
        "# PCA versus DPCA experiment summary",
        "",
        "## Research question",
        "Under normal-only fitting, a fixed normal-data threshold rule, and a comparable",
        "false-alarm budget, can a validation-selected DPCA configuration improve fault",
        "detection stability over the provided static PCA baseline?",
        "",
        "## Protocol",
        f"- Faults: {list(config.fault_ids)}",
        f"- Fault onset: sample {config.fault_onset}",
        f"- Training data: only `d00_train.csv` (500 samples)",
        f"- Threshold calibration: only `d00_test.csv` at the {config.threshold_quantile:.1%} quantile",
        f"- Validation data: fault-training files; final test data: fault-test files",
        f"- Candidate lags: {list(config.lag_candidates)}",
        f"- Candidate variance targets: {list(config.variance_candidates)}",
        f"- Variables per sample: {audit_summary['variables']}",
        f"- Feature rows audited: {audit_summary['feature_rows']}",
        f"- Normal-region labels: {audit_summary['normal_region']}",
        f"- Fault-region labels: {audit_summary['fault_region']}",
        f"- Exact duplicate rows: {audit_summary['duplicate_rows']}",
        f"- Identical train/test rows: {audit_summary['identical_train_test_rows']}",
        f"- Max absolute SMD across the normal train/test split: {audit_summary['max_absolute_smd_normal_split']:.4f}",
        f"- Variables with |SMD| > 0.2: {audit_summary['variables_with_absolute_smd_over_0_2']}",
        "",
        "## Candidate selection",
        f"- Selected configuration: **{improved_label}**",
        f"- Selected lag: {int(selected['lag'])}",
        f"- Selected variance target: {float(selected['variance_threshold']):.1%}",
        f"- Selected PCA components: {int(selected['n_components'])}",
        f"- Validation mean FDR: {float(selected['mean_validation_fdr']):.4f}",
        f"- Validation minimum fault FDR: {float(selected['min_validation_fdr']):.4f}",
        f"- Calibration FAR: {float(selected['calibration_far']):.4f}",
        f"- Rule: {selected['selection_rule']}",
        "",
        "The selection table uses only the independent fault-training simulations. The final",
        "fault-test files were not used to choose the lag, variance target, or threshold.",
        "",
        "## Baseline reproduction",
        f"- All reference checks passed: **{check['all_passed']}**",
        f"- PCA components: {check['actual']['n_components']}",
        f"- T2 threshold: {check['actual']['t2_threshold']:.4f}",
        f"- Q threshold: {check['actual']['q_threshold']:.4f}",
        f"- Calibration FAR on 960 normal test samples: {check['actual']['calibration_far']:.4f}",
        f"- IDV(4) pre-onset FAR: {check['actual']['idv4_far']:.4f}",
        f"- IDV(4) FDR: {check['actual']['idv4_fdr']:.4f}",
        f"- IDV(4) delay: {check['actual']['idv4_delay']} sample(s)",
        "",
        "## Final-test comparison",
        f"- {baseline_label} mean FDR: {base_agg['mean_fdr']:.4f}",
        f"- {improved_label} mean FDR: {improved_agg['mean_fdr']:.4f}",
        f"- {baseline_label} mean FAR: {base_agg['mean_far']:.4f}",
        f"- {improved_label} mean FAR: {improved_agg['mean_far']:.4f}",
        f"- IDV(5) FDR: {float(idv5_base['fdr']):.4f} -> {float(idv5_improved['fdr']):.4f}",
        f"- Faults with a higher FDR under the selected model: {improved_faults}",
        f"- Faults with a lower FDR under the selected model: {worsened_faults}",
        "",
        "### Per-fault comparison",
        "```text",
        comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "```",
        "",
        "## Ablation",
        "The four rows isolate the variance target and the one-step lag. The first row is",
        "the supplied PCA baseline; the last row is the validation-selected configuration.",
        "```text",
        ablation_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "```",
        "",
        "### What drives the change?",
        f"- Variance-only ({variance_label}) mean FDR: {float(variance_row['mean_fdr']):.4f}",
        f"- Lag-only ({lag_label}) mean FDR: {float(lag_row['mean_fdr']):.4f}",
        f"- Combined ({improved_label}) mean FDR: {float(selected_row['mean_fdr']):.4f}",
        f"- Combined minus variance-only mean FDR: {float(selected_row['mean_fdr'] - variance_row['mean_fdr']):+.4f}",
        f"- Combined minus variance-only mean FAR: {float(selected_row['mean_far'] - variance_row['mean_far']):+.4f}",
        f"- Combined minus variance-only mean delay: {float(selected_row['mean_delay_samples_detected'] - variance_row['mean_delay_samples_detected']):+.4f} samples",
        "",
        "The ablation therefore does not support attributing the large FDR gain to the",
        "one-step lag alone. The dominant effect is the less aggressive residual space;",
        "the lag changes the false-alarm/detection trade-off only marginally. This must be",
        "stated explicitly rather than describing the selected model as a general DPCA",
        "superiority result.",
        "",
        "## Robustness checks",
        "### Lag sensitivity at the selected variance target",
        "```text",
        lag_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "```",
        "",
        "### Variance sensitivity at the selected lag",
        "```text",
        variance_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "```",
        "",
        "### Threshold sensitivity at the selected model",
        "```text",
        quantile_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"),
        "```",
        "",
        "These sensitivity runs are diagnostic robustness checks on the final test files;",
        "the operating configuration was fixed before opening those test results.",
        "",
        "## Notes for interpretation",
        "- FAR is evaluated on the 160 normal samples preceding the fault in each test file.",
        "- FDR is the proportion of alarming samples from sample 161 to the end of the file.",
        "- Delay is measured in samples and converted to seconds with the 180 s interval.",
        "- IDV(5) is strongly compensated by the control loop, so a first alarm alone is",
        "  not evidence of sustained detection; its FDR must be reported with its delay.",
        "",
        "Full tables are in `results/tables/`; figures are in `results/figures/`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    """Run audit, baseline reproduction, selection, ablation, and reporting."""
    args = parse_args()
    config = ExperimentConfig.from_json(args.config)
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Audit all source files before fitting so data defects cannot silently
    # propagate into the modelling results.
    print(f"Auditing data: {data_dir}")
    audit = audit_dataset(data_dir, config.fault_ids, config.fault_onset)
    audit["files"].to_csv(tables_dir / "audit_files.csv", index=False)
    audit["label_counts"].to_csv(tables_dir / "audit_label_counts.csv", index=False)
    audit["variable_summary"].to_csv(tables_dir / "audit_variable_summary.csv", index=False)
    audit["split_overlap"].to_csv(tables_dir / "audit_split_overlap.csv", index=False)
    audit["distribution_shift"].to_csv(tables_dir / "audit_distribution_shift.csv", index=False)
    (tables_dir / "audit_issues.txt").write_text(
        "\n".join(audit["issues"]) + ("\n" if audit["issues"] else ""),
        encoding="utf-8",
    )
    print(json.dumps(audit["summary"], indent=2))
    if audit["issues"]:
        # Stop before creating model artefacts when the supplied data fail audit.
        print("Data audit failed:")
        for issue in audit["issues"]:
            print(f"  - {issue}")
        return 2

    bundle = load_dataset_bundle(data_dir, config)

    # Reproduce the supplied PCA-95% baseline first; Route B requires this
    # reference check before any optimisation result is considered.
    print("Running the supplied 95% PCA baseline...")
    baseline = run_protocol(
        bundle,
        config,
        lags=0,
        variance_threshold=config.variance_threshold,
        threshold_quantile=config.threshold_quantile,
    )
    baseline_label = config_label(baseline.lags, baseline.variance_threshold)
    check = reproduction_check(baseline)

    print("Selecting a configuration on the independent fault-validation files...")
    selection_table, selected = run_candidate_selection(bundle, config)
    selection_table.insert(0, "selected", selection_table.index == selected.name)
    selection_table.to_csv(tables_dir / "candidate_selection.csv", index=False)

    selected_lag = int(selected["lag"])
    selected_variance = float(selected["variance_threshold"])
    print(f"Selected lag={selected_lag}, variance={selected_variance:.4f}")

    print("Running the validation-selected configuration on the final test files...")
    # The selected settings are fixed here, so this is the only final-test use.
    improved = run_protocol(
        bundle,
        config,
        lags=selected_lag,
        variance_threshold=selected_variance,
        threshold_quantile=config.threshold_quantile,
    )
    improved_label = config_label(improved.lags, improved.variance_threshold)
    comparison = build_comparison(baseline, improved)

    print("Running the 2x2 ablation...")
    # These two runs isolate variance retention and lag addition around the
    # selected configuration, keeping every other protocol setting fixed.
    variance_only = run_protocol(
        bundle,
        config,
        lags=0,
        variance_threshold=selected_variance,
        threshold_quantile=config.threshold_quantile,
    )
    lag_only = run_protocol(
        bundle,
        config,
        lags=selected_lag,
        variance_threshold=config.variance_threshold,
        threshold_quantile=config.threshold_quantile,
    )
    ablation_runs = {
        baseline_label: baseline,
        config_label(0, selected_variance): variance_only,
        config_label(selected_lag, config.variance_threshold): lag_only,
        improved_label: improved,
    }
    ablation_summary, ablation_details = summarise_configurations(ablation_runs)

    baseline.metrics.to_csv(tables_dir / "baseline_metrics.csv", index=False)
    improved.metrics.to_csv(tables_dir / "selected_metrics.csv", index=False)
    comparison.to_csv(tables_dir / "model_comparison.csv", index=False)
    ablation_summary.to_csv(tables_dir / "ablation_summary.csv", index=False)
    ablation_details.to_csv(tables_dir / "ablation_per_fault.csv", index=False)

    print("Running sensitivity experiments...")
    # Sensitivity runs reuse the same final-test protocol and only vary the
    # factor named by each experiment.
    lag_details, lag_summary = run_sensitivity_lag(bundle, config, selected_variance)
    variance_details, variance_summary = run_sensitivity_variance(bundle, config, selected_lag)
    quantile_details, quantile_summary = run_sensitivity_quantile(
        bundle,
        config,
        selected_lag,
        selected_variance,
    )
    lag_details.to_csv(tables_dir / "sensitivity_lag_details.csv", index=False)
    lag_summary.to_csv(tables_dir / "sensitivity_lag_summary.csv", index=False)
    variance_details.to_csv(tables_dir / "sensitivity_variance_details.csv", index=False)
    variance_summary.to_csv(tables_dir / "sensitivity_variance_summary.csv", index=False)
    quantile_details.to_csv(tables_dir / "sensitivity_threshold_details.csv", index=False)
    quantile_summary.to_csv(tables_dir / "sensitivity_threshold_summary.csv", index=False)

    protocol = {
        # Persist the exact question, configuration, data audit, and reference
        # checks so the reported numbers can be traced back to one run.
        "research_question": (
            "Under normal-only fitting, a fixed normal-data threshold rule, and a "
            "comparable false-alarm budget, can a validation-selected DPCA "
            "configuration improve fault-detection stability over the provided "
            "static PCA baseline?"
        ),
        "config": config.as_dict(),
        "baseline_label": baseline_label,
        "selected_label": improved_label,
        "selected_configuration": selected.to_dict(),
        "baseline": baseline.metadata(),
        "selected": improved.metadata(),
        "ablation": ablation_summary.to_dict(orient="records"),
        "reproduction_check": check,
        "data_audit": audit["summary"],
    }
    (tables_dir / "protocol_summary.json").write_text(
        json.dumps(protocol, indent=2, default=json_default),
        encoding="utf-8",
    )

    print("Writing figures...")
    # Figures are regenerated from the same in-memory run objects as the tables.
    plot_baseline_fdr(baseline.metrics, figures_dir / "baseline_fdr.png")
    plot_model_comparison(
        comparison,
        figures_dir / "pca_vs_dpca.png",
        baseline_label=baseline_label,
        improved_label=improved_label,
    )
    for fault_id in (4, 5):
        plot_monitoring_curves(
            baseline.fault_scores[fault_id],
            improved.fault_scores[fault_id],
            baseline.thresholds,
            improved.thresholds,
            fault_id=fault_id,
            onset=config.fault_onset,
            path=figures_dir / f"monitoring_idv{fault_id}.png",
            baseline_label=baseline_label,
            improved_label=improved_label,
        )
    plot_peak_contributions(
        baseline.fault_scores[4],
        fault_id=4,
        model_name=baseline_label,
        onset=config.fault_onset,
        path=figures_dir / "contributions_pca_idv4.png",
    )
    plot_peak_contributions(
        improved.fault_scores[4],
        fault_id=4,
        model_name=improved_label,
        onset=config.fault_onset,
        path=figures_dir / "contributions_selected_idv4.png",
    )
    plot_ablation(ablation_summary, ablation_details, figures_dir / "ablation.png")
    plot_lag_sensitivity(
        lag_summary,
        figures_dir / "lag_sensitivity.png",
        variance_threshold=selected_variance,
    )
    plot_variance_sensitivity(
        variance_summary,
        variance_details,
        figures_dir / "variance_sensitivity.png",
        lag=selected_lag,
    )

    write_summary(
        output_dir / "analysis_summary.md",
        config,
        audit["summary"],
        baseline,
        improved,
        baseline_label,
        improved_label,
        comparison,
        selected,
        ablation_summary,
        lag_summary,
        variance_summary,
        quantile_summary,
        check,
    )

    print("\nPer-fault comparison:")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nAblation summary:")
    print(ablation_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBaseline reference checks passed: {check['all_passed']}")
    print(f"Outputs written to: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
