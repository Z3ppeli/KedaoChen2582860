"""Configuration loading and path defaults."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "experiment.json"
DEFAULT_DATA_DIR = (
    PROJECT_ROOT.parent
    / "Case_4_ConditionMonitoring"
    / "TE_project"
    / "data"
    / "subset_5faults"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class ExperimentConfig:
    """Constants that define the monitoring protocol."""

    fault_ids: tuple[int, ...]
    fault_onset: int
    sampling_interval_seconds: int
    variance_threshold: float
    variance_candidates: tuple[float, ...]
    lag_candidates: tuple[int, ...]
    selection_far_limit: float
    threshold_quantile: float
    lag_sensitivity: tuple[int, ...]
    variance_sensitivity: tuple[float, ...]
    threshold_sensitivity: tuple[float, ...]
    random_seed: int

    @classmethod
    def from_json(cls, path: Path) -> "ExperimentConfig":
        """Read a JSON protocol file and convert lists to immutable tuples."""
        with path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls(
            fault_ids=tuple(raw["fault_ids"]),
            fault_onset=int(raw["fault_onset"]),
            sampling_interval_seconds=int(raw["sampling_interval_seconds"]),
            variance_threshold=float(raw["variance_threshold"]),
            variance_candidates=tuple(float(value) for value in raw["variance_candidates"]),
            lag_candidates=tuple(int(value) for value in raw["lag_candidates"]),
            selection_far_limit=float(raw["selection_far_limit"]),
            threshold_quantile=float(raw["threshold_quantile"]),
            lag_sensitivity=tuple(raw["lag_sensitivity"]),
            variance_sensitivity=tuple(float(value) for value in raw["variance_sensitivity"]),
            threshold_sensitivity=tuple(float(value) for value in raw["threshold_sensitivity"]),
            random_seed=int(raw["random_seed"]),
        )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation for the protocol record."""
        return {
            "fault_ids": list(self.fault_ids),
            "fault_onset": self.fault_onset,
            "sampling_interval_seconds": self.sampling_interval_seconds,
            "variance_threshold": self.variance_threshold,
            "variance_candidates": list(self.variance_candidates),
            "lag_candidates": list(self.lag_candidates),
            "selection_far_limit": self.selection_far_limit,
            "threshold_quantile": self.threshold_quantile,
            "lag_sensitivity": list(self.lag_sensitivity),
            "variance_sensitivity": list(self.variance_sensitivity),
            "threshold_sensitivity": list(self.threshold_sensitivity),
            "random_seed": self.random_seed,
        }
