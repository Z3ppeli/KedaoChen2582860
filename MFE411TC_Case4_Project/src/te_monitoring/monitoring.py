"""PCA/DPCA fitting, monitoring scores, thresholds, and fault metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .features import aggregate_contributions, build_lagged_features


@dataclass(frozen=True)
class PCAMonitor:
    """A fitted standardiser and PCA model with a fixed lag length."""

    scaler: StandardScaler
    pca: PCA
    lags: int
    base_columns: tuple[str, ...]
    variance_threshold: float

    @property
    def n_components(self) -> int:
        """Return the number of principal components kept by the fitted model."""
        return int(self.pca.n_components_)

    @property
    def model_name(self) -> str:
        """Return the compact model label used in all result tables."""
        return "PCA" if self.lags == 0 else f"DPCA-{self.lags}"


@dataclass(frozen=True)
class ScoreResult:
    """T-squared, Q, and per-variable residual contributions."""

    scores: pd.DataFrame
    contributions: pd.DataFrame


@dataclass(frozen=True)
class ThresholdResult:
    """Calibrated thresholds and false-alarm rate on normal test data."""

    t2_threshold: float
    q_threshold: float
    calibration_far: float
    calibration_samples: int


def fit_monitor(
    train_frame: pd.DataFrame,
    lags: int,
    variance_threshold: float,
    random_seed: int,
) -> PCAMonitor:
    """Fit a standardiser and PCA on normal training data only."""
    # The lagged matrix and scaler are fitted together so DPCA scores always
    # use the same column order and scaling as the training data.
    lagged, _ = build_lagged_features(train_frame, lags)
    scaler = StandardScaler().fit(lagged)
    scaled = scaler.transform(lagged)
    pca = PCA(
        n_components=variance_threshold,
        svd_solver="full",
        random_state=random_seed,
    ).fit(scaled)
    return PCAMonitor(
        scaler=scaler,
        pca=pca,
        lags=lags,
        base_columns=tuple(str(column) for column in train_frame.columns),
        variance_threshold=variance_threshold,
    )


def score_samples(monitor: PCAMonitor, frame: pd.DataFrame) -> ScoreResult:
    """Compute T-squared, Q, and residual contributions for a data frame."""
    # Lagging removes rows without a full history. ``original_index`` maps each
    # remaining score back to the one-based sample position in the input file.
    lagged, original_index = build_lagged_features(frame, monitor.lags)
    scaled = monitor.scaler.transform(lagged)
    component_scores = monitor.pca.transform(scaled)
    reconstructed = monitor.pca.inverse_transform(component_scores)
    residuals = scaled - reconstructed

    # T-squared measures distance inside the retained score space. Q measures
    # the squared reconstruction error left outside that space.
    variance = monitor.pca.explained_variance_
    t2 = np.sum((component_scores / np.sqrt(variance)) ** 2, axis=1)
    q = np.sum(residuals**2, axis=1)
    scores = pd.DataFrame(
        {
            "original_index": original_index + 1,
            "t2": t2,
            "q": q,
        }
    )
    raw_contributions = pd.DataFrame(
        residuals**2,
        columns=lagged.columns,
        index=scores.index,
    )
    contributions = aggregate_contributions(raw_contributions)
    # Keep the sample mapping with contributions so plots can select a fault
    # window without relying on the shortened lagged-frame index.
    contributions.insert(0, "original_index", scores["original_index"].to_numpy())
    return ScoreResult(scores=scores, contributions=contributions)


def calibrate_thresholds(
    monitor: PCAMonitor,
    normal_frame: pd.DataFrame,
    quantile: float,
) -> ThresholdResult:
    """Set T-squared and Q thresholds on normal test data."""
    result = score_samples(monitor, normal_frame)
    t2_threshold = float(np.quantile(result.scores["t2"], quantile))
    q_threshold = float(np.quantile(result.scores["q"], quantile))
    alarm = (result.scores["t2"] > t2_threshold) | (result.scores["q"] > q_threshold)
    return ThresholdResult(
        t2_threshold=t2_threshold,
        q_threshold=q_threshold,
        calibration_far=float(alarm.mean()),
        calibration_samples=int(len(result.scores)),
    )


def evaluate_fault(
    score_result: ScoreResult,
    thresholds: ThresholdResult,
    fault_id: int,
    fault_name: str,
    onset: int,
    sampling_interval_seconds: int,
    model_name: str,
) -> dict[str, object]:
    """Evaluate one fault file under the common detection protocol."""
    scores = score_result.scores
    # An alarm is raised when either monitoring statistic crosses its own
    # threshold. The separate flags are retained for diagnostic reporting.
    alarm_t2 = scores["t2"] > thresholds.t2_threshold
    alarm_q = scores["q"] > thresholds.q_threshold
    alarm = alarm_t2 | alarm_q
    pre_onset = scores["original_index"] < onset
    fault_region = scores["original_index"] >= onset

    far = float(alarm[pre_onset].mean()) if pre_onset.any() else float("nan")
    fdr_t2 = float(alarm_t2[fault_region].mean())
    fdr_q = float(alarm_q[fault_region].mean())
    fdr = float(alarm[fault_region].mean())

    detected = scores.loc[fault_region & alarm, "original_index"]
    if len(detected):
        # Delay is one-based: an alarm on the onset sample has delay 1.
        first_alarm_sample = int(detected.iloc[0])
        delay_samples = first_alarm_sample - onset + 1
        delay_seconds = delay_samples * sampling_interval_seconds
    else:
        first_alarm_sample = None
        delay_samples = None
        delay_seconds = None

    return {
        "model": model_name,
        "fault_id": fault_id,
        "fault_name": fault_name,
        "fdr_t2": fdr_t2,
        "fdr_q": fdr_q,
        "fdr": fdr,
        "far": far,
        "first_alarm_sample": first_alarm_sample,
        "delay_samples": delay_samples,
        "delay_seconds": delay_seconds,
        "n_pre_onset": int(pre_onset.sum()),
        "n_fault_region": int(fault_region.sum()),
    }
