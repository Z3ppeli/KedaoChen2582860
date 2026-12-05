"""Data loading, schema validation, and audit helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_COLUMNS = tuple(
    [f"XMEAS_{index}" for index in range(1, 42)]
    + [f"XMV_{index}" for index in range(1, 12)]
)

FAULT_INFO = {
    1: {
        "name": "A/C feed ratio, B composition constant (stream 4)",
        "type": "Step",
    },
    4: {
        "name": "Reactor cooling-water inlet temperature",
        "type": "Step",
    },
    5: {
        "name": "Condenser cooling-water inlet temperature",
        "type": "Step",
    },
    6: {
        "name": "A feed loss (stream 1)",
        "type": "Step",
    },
    7: {
        "name": "C header pressure loss - reduced availability (stream 4)",
        "type": "Step",
    },
}


def expected_files(fault_ids: tuple[int, ...]) -> tuple[str, ...]:
    """Return the feature-file names required by the experiment."""
    names = ["d00_train.csv", "d00_test.csv"]
    for fault_id in fault_ids:
        names.extend([f"d{fault_id:02d}_train.csv", f"d{fault_id:02d}_test.csv"])
    return tuple(names)


def load_feature_file(path: Path) -> pd.DataFrame:
    """Load one numeric feature file and enforce the 52-column schema."""
    frame = pd.read_csv(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    if tuple(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns in {path.name}: {list(frame.columns)}")
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError(f"Non-numeric or missing values found in {path.name}")
    return numeric


def load_labels(data_dir: Path) -> pd.DataFrame:
    """Load the per-sample label table and coerce its key fields."""
    path = data_dir / "labels.csv"
    labels = pd.read_csv(path)
    required = {"file", "sample_index", "fault_id", "is_fault", "phase"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"labels.csv is missing fields: {sorted(missing)}")
    labels["sample_index"] = labels["sample_index"].astype(int)
    labels["fault_id"] = labels["fault_id"].astype(int)
    labels["is_fault"] = labels["is_fault"].astype(int)
    return labels


def _row_hash_set(frame: pd.DataFrame) -> set[int]:
    """Return hashes of complete rows for exact cross-split overlap checks."""
    hashes = pd.util.hash_pandas_object(frame, index=False)
    return set(int(value) for value in hashes.to_numpy())


def build_split_overlap(loaded: dict[str, pd.DataFrame], fault_ids: tuple[int, ...]) -> pd.DataFrame:
    """Check whether each train/test pair shares exactly identical samples."""
    pairs = [("d00_train.csv", "d00_test.csv")]
    pairs.extend(
        (f"d{fault_id:02d}_train.csv", f"d{fault_id:02d}_test.csv")
        for fault_id in fault_ids
    )
    rows: list[dict[str, object]] = []
    for train_name, test_name in pairs:
        if train_name not in loaded or test_name not in loaded:
            continue
        overlap = _row_hash_set(loaded[train_name]) & _row_hash_set(loaded[test_name])
        rows.append(
            {
                "train_file": train_name,
                "test_file": test_name,
                "identical_rows": len(overlap),
                "train_rows": len(loaded[train_name]),
                "test_rows": len(loaded[test_name]),
            }
        )
    return pd.DataFrame(rows)


def build_variable_summary(loaded: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise variables and quantify normal-train/normal-test distribution shift."""
    normal_train = loaded.get("d00_train.csv")
    normal_test = loaded.get("d00_test.csv")
    if normal_train is None or normal_test is None:
        return pd.DataFrame(), pd.DataFrame()

    all_values = pd.concat(loaded.values(), ignore_index=True)
    summary_rows: list[dict[str, object]] = []
    shift_rows: list[dict[str, object]] = []
    for column in EXPECTED_COLUMNS:
        train_values = normal_train[column]
        test_values = normal_test[column]
        median = float(train_values.median())
        mad = float((train_values - median).abs().median())
        low = float(train_values.quantile(0.001))
        high = float(train_values.quantile(0.999))
        outside = (all_values[column] < low) | (all_values[column] > high)
        # 1.4826 rescales the median absolute deviation to an approximately
        # normal-equivalent standard deviation without relying on the mean.
        robust_limit = 6.0 * 1.4826 * mad
        robust_outliers = (
            int(((all_values[column] - median).abs() > robust_limit).sum())
            if robust_limit > 0
            else 0
        )
        summary_rows.append(
            {
                "variable": column,
                "normal_train_min": float(train_values.min()),
                "normal_train_max": float(train_values.max()),
                "normal_train_mean": float(train_values.mean()),
                "normal_train_std": float(train_values.std()),
                "normal_train_q001": low,
                "normal_train_q999": high,
                "values_outside_normal_q001_q999": int(outside.sum()),
                "robust_outliers_vs_normal": robust_outliers,
            }
        )

        train_mean = float(train_values.mean())
        train_std = float(train_values.std())
        test_mean = float(test_values.mean())
        smd = (test_mean - train_mean) / train_std if train_std > 0 else np.nan
        shift_rows.append(
            {
                "variable": column,
                "normal_train_mean": train_mean,
                "normal_test_mean": test_mean,
                "standardised_mean_difference": smd,
                "absolute_smd": abs(smd) if pd.notna(smd) else np.nan,
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(shift_rows)


def audit_dataset(data_dir: Path, fault_ids: tuple[int, ...], onset: int) -> dict[str, object]:
    """Validate the supplied subset and return audit tables plus issue messages."""
    # Collect every inconsistency instead of stopping at the first one, so the
    # main program can report all data problems in a single run.
    feature_dir = data_dir / "features"
    files = expected_files(fault_ids)
    issues: list[str] = []
    file_rows: list[dict[str, object]] = []
    loaded: dict[str, pd.DataFrame] = {}

    for name in files:
        path = feature_dir / name
        if not path.exists():
            issues.append(f"Missing feature file: {name}")
            continue
        frame = load_feature_file(path)
        loaded[name] = frame
        missing_cells = int(frame.isna().sum().sum())
        duplicate_rows = int(frame.duplicated().sum())
        file_rows.append(
            {
                "file": name,
                "rows": int(len(frame)),
                "columns": int(frame.shape[1]),
                "missing_cells": missing_cells,
                "duplicate_rows": duplicate_rows,
                "duplicate_fraction": duplicate_rows / len(frame) if len(frame) else 0.0,
                "schema_ok": True,
            }
        )
        if missing_cells:
            issues.append(f"{name}: {missing_cells} missing cells")
        if duplicate_rows:
            issues.append(f"{name}: {duplicate_rows} exact duplicate rows")

    labels = load_labels(data_dir)
    labels_by_file = labels.groupby("file")
    for name, frame in loaded.items():
        if name not in labels_by_file.groups:
            issues.append(f"No labels for {name}")
            continue
        group = labels_by_file.get_group(name).sort_values("sample_index")
        if len(group) != len(frame):
            issues.append(f"{name}: {len(frame)} rows but {len(group)} labels")
        if group["sample_index"].tolist() != list(range(1, len(frame) + 1)):
            issues.append(f"{name}: sample_index is not 1..n")

        expected_fault = 0 if name.startswith("d00_") else int(name[1:3])
        if set(group["fault_id"].unique()) != {expected_fault}:
            issues.append(f"{name}: unexpected fault_id values")

        if name.startswith("d00_"):
            if set(group["is_fault"].unique()) != {0} or set(group["phase"].unique()) != {"normal"}:
                issues.append(f"{name}: normal file contains fault labels")
        elif name.endswith("_train.csv"):
            if set(group["is_fault"].unique()) != {1} or set(group["phase"].unique()) != {"fault"}:
                issues.append(f"{name}: fault-training labels are inconsistent")
        else:
            # Fault-test labels must change phase and fault flag exactly at the
            # configured onset. This catches off-by-one split errors.
            expected_phase = group["sample_index"].lt(onset).map({True: "normal", False: "fault"})
            if not (group["phase"] == expected_phase).all():
                issues.append(f"{name}: fault-test phase does not start at sample {onset}")
            expected_flag = group["sample_index"].lt(onset).map({True: 0, False: 1})
            if not (group["is_fault"] == expected_flag).all():
                issues.append(f"{name}: is_fault values disagree with the onset")

    file_table = pd.DataFrame(file_rows).sort_values("file").reset_index(drop=True)
    split_overlap = build_split_overlap(loaded, fault_ids)
    variable_summary, distribution_shift = build_variable_summary(loaded)

    for row in split_overlap.itertuples(index=False):
        if int(row.identical_rows) > 0:
            issues.append(
                f"{row.train_file} and {row.test_file} share {row.identical_rows} identical rows"
            )

    label_counts = (
        labels.groupby(["file", "phase"])["fault_id"]
        .agg(["count", "nunique"])
        .reset_index()
        .rename(columns={"count": "samples", "nunique": "fault_ids"})
    )
    max_abs_smd = (
        float(distribution_shift["absolute_smd"].max())
        if not distribution_shift.empty
        else float("nan")
    )
    n_smd_over_02 = (
        int((distribution_shift["absolute_smd"] > 0.2).sum())
        if not distribution_shift.empty
        else 0
    )
    summary = {
        "feature_rows": int(file_table["rows"].sum()) if not file_table.empty else 0,
        "feature_files": int(len(file_table)),
        "variables": int(len(EXPECTED_COLUMNS)),
        "label_rows": int(len(labels)),
        "normal_region": int((labels["is_fault"] == 0).sum()),
        "fault_region": int((labels["is_fault"] == 1).sum()),
        "duplicate_rows": int(file_table["duplicate_rows"].sum()) if not file_table.empty else 0,
        "identical_train_test_rows": int(split_overlap["identical_rows"].sum())
        if not split_overlap.empty
        else 0,
        "max_absolute_smd_normal_split": max_abs_smd,
        "variables_with_absolute_smd_over_0_2": n_smd_over_02,
        "issue_count": len(issues),
    }
    return {
        "files": file_table,
        "labels": labels,
        "label_counts": label_counts,
        "variable_summary": variable_summary,
        "split_overlap": split_overlap,
        "distribution_shift": distribution_shift,
        "issues": issues,
        "summary": summary,
    }
