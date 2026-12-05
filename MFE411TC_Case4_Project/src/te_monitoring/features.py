"""Feature-engineering helpers for static PCA and dynamic PCA."""

from __future__ import annotations

import numpy as np
import pandas as pd


LAG_SEPARATOR = "__lag"


def build_lagged_features(
    frame: pd.DataFrame, lags: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Stack current and lagged observations, dropping rows without full history.

    The returned index array contains zero-based positions in the original
    frame, which allows scores to be mapped back to the TE sample timeline.
    """
    if lags < 0:
        raise ValueError("lags must be non-negative")
    if lags == 0:
        return frame.reset_index(drop=True).copy(), np.arange(len(frame))

    # Each lag is a separate block. Current values keep their original names;
    # lagged blocks get a suffix so contributions can later be grouped again.
    parts: list[pd.DataFrame] = []
    for lag in range(lags + 1):
        shifted = frame.shift(lag)
        if lag == 0:
            shifted.columns = [str(column) for column in frame.columns]
        else:
            shifted.columns = [
                f"{column}{LAG_SEPARATOR}{lag}" for column in frame.columns
            ]
        parts.append(shifted)

    stacked = pd.concat(parts, axis=1)
    # Boundary rows contain NaN because a complete lag history is unavailable.
    # Their original integer positions are returned for timeline alignment.
    valid = stacked.dropna(how="any").index.to_numpy(dtype=int)
    stacked = stacked.loc[valid].reset_index(drop=True)
    return stacked, valid


def aggregate_contributions(contributions: pd.DataFrame) -> pd.DataFrame:
    """Sum squared residuals across lagged copies of each original variable."""
    # ``XMEAS_1`` and ``XMEAS_1__lag1`` belong to the same physical variable, so
    # their squared residuals are added before ranking variable contributions.
    grouped: dict[str, list[str]] = {}
    for column in contributions.columns:
        base = str(column).split(LAG_SEPARATOR, 1)[0]
        grouped.setdefault(base, []).append(column)
    return pd.DataFrame(
        {
            base: contributions[columns].sum(axis=1)
            for base, columns in grouped.items()
        },
        index=contributions.index,
    )


def top_contributors(contributions: pd.DataFrame, top_n: int = 15) -> pd.Series:
    """Return the variables with the largest mean squared residual in a window."""
    if contributions.empty:
        return pd.Series(dtype=float)
    return contributions.mean(axis=0).sort_values(ascending=False).head(top_n)
