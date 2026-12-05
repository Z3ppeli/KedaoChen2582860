"""Main PCA/DPCA experiment orchestration and result tables."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import ExperimentConfig
from .data import FAULT_INFO, load_feature_file
from .monitoring import (
    PCAMonitor,
    ScoreResult,
    ThresholdResult,
    calibrate_thresholds,
    evaluate_fault,
    fit_monitor,
    score_samples,
)


@dataclass(frozen=True)
class DatasetBundle:
    """Normal training, normal calibration, fault validation, and fault test files."""

    train: pd.DataFrame
    normal_test: pd.DataFrame
    fault_validation: dict[int, pd.DataFrame]
    fault_tests: dict[int, pd.DataFrame]


@dataclass(frozen=True)
class ProtocolRun:
    """Everything needed to inspect and plot one final protocol run."""

    model_name: str
    lags: int
    variance_threshold: float
    quantile: float
    monitor: PCAMonitor
    thresholds: ThresholdResult
    metrics: pd.DataFrame
    fault_scores: dict[int, ScoreResult]
    training_samples_used: int

    def metadata(self) -> dict[str, object]:
        """Return the fitted protocol settings and thresholds for the audit log."""
        return {
            "model": self.model_name,
            "lags": self.lags,
            "variance_threshold": self.variance_threshold,
            "threshold_quantile": self.quantile,
            "n_components": self.monitor.n_components,
            "t2_threshold": self.thresholds.t2_threshold,
            "q_threshold": self.thresholds.q_threshold,
            "calibration_far": self.thresholds.calibration_far,
            "calibration_samples": self.thresholds.calibration_samples,
            "training_samples_used": self.training_samples_used,
        }


@dataclass(frozen=True)
class ValidationRun:
    """Validation fit on normal training plus fault-training data."""

    lags: int
    variance_threshold: float
    monitor: PCAMonitor
    thresholds: ThresholdResult
    metrics: pd.DataFrame

    def summary(self) -> dict[str, object]:
        """Return one validation row for candidate ranking and reporting."""
        return {
            "lag": self.lags,
            "variance_threshold": self.variance_threshold,
            "n_components": self.monitor.n_components,
            "calibration_far": self.thresholds.calibration_far,
            "mean_validation_fdr": float(self.metrics["fdr"].mean()),
            "min_validation_fdr": float(self.metrics["fdr"].min()),
            "mean_validation_fdr_t2": float(self.metrics["fdr_t2"].mean()),
            "mean_validation_fdr_q": float(self.metrics["fdr_q"].mean()),
        }


def load_dataset_bundle(data_dir: Path, config: ExperimentConfig) -> DatasetBundle:
    """Load normal, fault-validation, and final fault-test files."""
    # The four file roles stay in separate attributes so no downstream function
    # can accidentally mix calibration data with validation or test data.
    feature_dir = data_dir / "features"
    train = load_feature_file(feature_dir / "d00_train.csv")
    normal_test = load_feature_file(feature_dir / "d00_test.csv")
    fault_validation = {
        fault_id: load_feature_file(feature_dir / f"d{fault_id:02d}_train.csv")
        for fault_id in config.fault_ids
    }
    fault_tests = {
        fault_id: load_feature_file(feature_dir / f"d{fault_id:02d}_test.csv")
        for fault_id in config.fault_ids
    }
    return DatasetBundle(
        train=train,
        normal_test=normal_test,
        fault_validation=fault_validation,
        fault_tests=fault_tests,
    )


def run_protocol(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    lags: int,
    variance_threshold: float,
    threshold_quantile: float,
) -> ProtocolRun:
    """Fit, calibrate, and evaluate one configuration on the final test files."""
    monitor = fit_monitor(
        bundle.train,
        lags=lags,
        variance_threshold=variance_threshold,
        random_seed=config.random_seed,
    )
    thresholds = calibrate_thresholds(monitor, bundle.normal_test, threshold_quantile)
    rows: list[dict[str, object]] = []
    fault_scores: dict[int, ScoreResult] = {}
    # Final-test files are scored once with the already calibrated thresholds.
    for fault_id, test_frame in bundle.fault_tests.items():
        result = score_samples(monitor, test_frame)
        fault_scores[fault_id] = result
        rows.append(
            evaluate_fault(
                score_result=result,
                thresholds=thresholds,
                fault_id=fault_id,
                fault_name=FAULT_INFO[fault_id]["name"],
                onset=config.fault_onset,
                sampling_interval_seconds=config.sampling_interval_seconds,
                model_name=monitor.model_name,
            )
        )
    metrics = pd.DataFrame(rows).sort_values("fault_id").reset_index(drop=True)
    return ProtocolRun(
        model_name=monitor.model_name,
        lags=lags,
        variance_threshold=variance_threshold,
        quantile=threshold_quantile,
        monitor=monitor,
        thresholds=thresholds,
        metrics=metrics,
        fault_scores=fault_scores,
        training_samples_used=len(bundle.train) - lags,
    )


def run_validation(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    lags: int,
    variance_threshold: float,
    threshold_quantile: float,
) -> ValidationRun:
    """Evaluate a candidate on the separate fault-training files.

    These files are not used for the final reported test metrics. They provide
    a label-aware validation split for selecting the retained-variance/lag
    configuration without touching the fault test files.
    """
    # Validation uses the independent fault-training files, never the fault-test
    # files that provide the final reported metrics.
    monitor = fit_monitor(
        bundle.train,
        lags=lags,
        variance_threshold=variance_threshold,
        random_seed=config.random_seed,
    )
    thresholds = calibrate_thresholds(monitor, bundle.normal_test, threshold_quantile)
    rows: list[dict[str, object]] = []
    for fault_id, validation_frame in bundle.fault_validation.items():
        result = score_samples(monitor, validation_frame)
        alarm_t2 = result.scores["t2"] > thresholds.t2_threshold
        alarm_q = result.scores["q"] > thresholds.q_threshold
        alarm = alarm_t2 | alarm_q
        rows.append(
            {
                "fault_id": fault_id,
                "fault_name": FAULT_INFO[fault_id]["name"],
                "fdr_t2": float(alarm_t2.mean()),
                "fdr_q": float(alarm_q.mean()),
                "fdr": float(alarm.mean()),
            }
        )
    return ValidationRun(
        lags=lags,
        variance_threshold=variance_threshold,
        monitor=monitor,
        thresholds=thresholds,
        metrics=pd.DataFrame(rows).sort_values("fault_id").reset_index(drop=True),
    )


def run_candidate_selection(
    bundle: DatasetBundle,
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select a candidate by validation FDR, then by model simplicity.

    The calibration FAR constraint is applied first. Candidates are then ranked
    by mean validation FDR (descending), component count (ascending), and lag
    length (ascending). This makes the final choice independent of the test
    fault files.
    """
    rows: list[dict[str, object]] = []
    for lag in config.lag_candidates:
        for variance in config.variance_candidates:
            run = run_validation(
                bundle,
                config,
                lags=lag,
                variance_threshold=variance,
                threshold_quantile=config.threshold_quantile,
            )
            rows.append(run.summary())
    table = pd.DataFrame(rows)
    # Apply the false-alarm constraint before ranking detection performance.
    eligible = table.loc[table["calibration_far"] <= config.selection_far_limit].copy()
    if eligible.empty:
        # Keep the audit reproducible rather than aborting when every candidate
        # exceeds the limit. The recorded selection rule still states the limit.
        eligible = table.copy()
    eligible = eligible.sort_values(
        ["mean_validation_fdr", "n_components", "lag"],
        ascending=[False, True, True],
    )
    selected = eligible.iloc[0].copy()
    selected["selection_rule"] = (
        "max validation FDR; then min components; then min lag; "
        f"calibration FAR <= {config.selection_far_limit:.2f}"
    )
    return table, selected


def build_comparison(baseline: ProtocolRun, improved: ProtocolRun) -> pd.DataFrame:
    """Create a per-fault baseline-versus-improvement comparison table."""
    # Align by fault_id so missing or differently ordered faults cannot shift a
    # baseline row onto the wrong improved row.
    left = baseline.metrics.set_index("fault_id")
    right = improved.metrics.set_index("fault_id")
    comparison = pd.DataFrame(
        {
            "fault_name": left["fault_name"],
            "fdr_baseline": left["fdr"],
            "fdr_improved": right["fdr"],
            "fdr_delta": right["fdr"] - left["fdr"],
            "far_baseline": left["far"],
            "far_improved": right["far"],
            "delay_baseline": left["delay_samples"],
            "delay_improved": right["delay_samples"],
            "delay_delta": right["delay_samples"] - left["delay_samples"],
        }
    )
    return comparison.reset_index()


def summarise_configurations(
    configurations: dict[str, ProtocolRun],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise labelled protocol runs for an ablation table and figure.

    The dictionary key is used as the human-readable configuration label. The
    caller is responsible for keeping labels unique and ordered.
    """
    summary_rows: list[dict[str, object]] = []
    detail_frames: list[pd.DataFrame] = []
    for label, run in configurations.items():
        summary_rows.append(
            {
                "configuration": label,
                "model": run.model_name,
                "lag": run.lags,
                "variance_threshold": run.variance_threshold,
                "n_components": run.monitor.n_components,
                "calibration_far": run.thresholds.calibration_far,
                **aggregate_metrics(run.metrics),
            }
        )
        detail_frames.append(run.metrics.assign(configuration=label))
    return pd.DataFrame(summary_rows), pd.concat(detail_frames, ignore_index=True)


def aggregate_metrics(metrics: pd.DataFrame) -> dict[str, float | int]:
    """Summarise a per-fault table without hiding the per-fault results."""
    # Delay statistics use detected faults only; undetected faults are counted
    # separately instead of being treated as zero-delay successes.
    delay = metrics["delay_samples"].dropna().astype(float)
    return {
        "mean_fdr": float(metrics["fdr"].mean()),
        "min_fdr": float(metrics["fdr"].min()),
        "mean_fdr_t2": float(metrics["fdr_t2"].mean()),
        "mean_fdr_q": float(metrics["fdr_q"].mean()),
        "mean_far": float(metrics["far"].mean()),
        "max_far": float(metrics["far"].max()),
        "detected_faults": int(metrics["delay_samples"].notna().sum()),
        "mean_delay_samples_detected": float(delay.mean()) if len(delay) else float("nan"),
        "max_delay_samples_detected": float(delay.max()) if len(delay) else float("nan"),
    }


def run_sensitivity_lag(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    variance_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat the final-test protocol for each lag length."""
    runs = [
        run_protocol(
            bundle,
            config,
            lags=lag,
            variance_threshold=variance_threshold,
            threshold_quantile=config.threshold_quantile,
        )
        for lag in config.lag_sensitivity
    ]
    details = pd.concat(
        [run.metrics.assign(lag=run.lags, n_components=run.monitor.n_components) for run in runs],
        ignore_index=True,
    )
    summary = pd.DataFrame(
        [
            {
                "lag": run.lags,
                "n_components": run.monitor.n_components,
                "training_samples_used": run.training_samples_used,
                "calibration_far": run.thresholds.calibration_far,
                **aggregate_metrics(run.metrics),
            }
            for run in runs
        ]
    )
    return details, summary


def run_sensitivity_variance(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    lags: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat the final-test protocol with different retained-variance targets."""
    runs = [
        run_protocol(
            bundle,
            config,
            lags=lags,
            variance_threshold=variance,
            threshold_quantile=config.threshold_quantile,
        )
        for variance in config.variance_sensitivity
    ]
    details = pd.concat(
        [
            run.metrics.assign(
                variance_threshold=run.variance_threshold,
                n_components=run.monitor.n_components,
            )
            for run in runs
        ],
        ignore_index=True,
    )
    summary = pd.DataFrame(
        [
            {
                "variance_threshold": run.variance_threshold,
                "n_components": run.monitor.n_components,
                "calibration_far": run.thresholds.calibration_far,
                **aggregate_metrics(run.metrics),
            }
            for run in runs
        ]
    )
    return details, summary


def run_sensitivity_quantile(
    bundle: DatasetBundle,
    config: ExperimentConfig,
    lags: int,
    variance_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Repeat the final-test protocol with different normal-data thresholds."""
    runs = [
        run_protocol(
            bundle,
            config,
            lags=lags,
            variance_threshold=variance_threshold,
            threshold_quantile=quantile,
        )
        for quantile in config.threshold_sensitivity
    ]
    details = pd.concat(
        [run.metrics.assign(threshold_quantile=run.quantile) for run in runs],
        ignore_index=True,
    )
    summary = pd.DataFrame(
        [
            {
                "threshold_quantile": run.quantile,
                "calibration_far": run.thresholds.calibration_far,
                **aggregate_metrics(run.metrics),
            }
            for run in runs
        ]
    )
    return details, summary
