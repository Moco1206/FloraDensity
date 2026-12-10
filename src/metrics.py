"""Benchmark evaluation metrics for FloraDensity.

Implements global and per-organ MAE, RMSE, and R^2 calculations matching the
SSOT formulas in `docs/specs/03-benchmark-and-error-analysis.md` and consistent
with `scikit-learn`.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def compute_counting_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 for object counting predictions.

    Args:
        y_true: Ground-truth object counts (length N).
        y_pred: Predicted object counts (length N).

    Returns:
        Dictionary with keys `n_samples`, `mae`, `rmse`, and `r2`.

    Raises:
        ValueError: If inputs are empty or have mismatched lengths.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    if true_arr.ndim != 1 or pred_arr.ndim != 1:
        raise ValueError(
            f"Expected 1D arrays for y_true and y_pred, got shapes {true_arr.shape} and {pred_arr.shape}."
        )
    if len(true_arr) == 0 or len(true_arr) != len(pred_arr):
        raise ValueError(
            f"y_true and y_pred must be non-empty and have equal length; got {len(true_arr)} and {len(pred_arr)}."
        )

    diff = true_arr - pred_arr
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))

    ss_res = float(np.sum(diff**2))
    ss_tot = float(np.sum((true_arr - np.mean(true_arr)) ** 2))
    if len(true_arr) < 2:
        r2 = float("nan")
    elif ss_tot == 0.0:
        r2 = 1.0 if ss_res == 0.0 else 0.0
    else:
        r2 = float(1.0 - (ss_res / ss_tot))

    return {
        "n_samples": int(len(true_arr)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def aggregate_metrics_by_organ(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate counting metrics grouped by the `organ` column.

    Args:
        df: DataFrame containing at least `organ`, `gt_count`, and `pred_count`.

    Returns:
        DataFrame with columns `organ`, `n_samples`, `mae`, `rmse`, and `r2`,
        sorted alphabetically by `organ`.
    """
    required_cols = {"organ", "gt_count", "pred_count"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")

    rows: list[dict[str, float | int | str]] = []
    for organ, group in df.groupby("organ", sort=True):
        metrics = compute_counting_metrics(group["gt_count"].to_numpy(), group["pred_count"].to_numpy())
        rows.append({"organ": str(organ), **metrics})

    return pd.DataFrame(rows, columns=["organ", "n_samples", "mae", "rmse", "r2"])


def evaluate_benchmark_dataframe(df: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute both global and per-organ counting metrics from a benchmark DataFrame.

    Args:
        df: DataFrame following the 8-column schema in Spec 01.

    Returns:
        Tuple `(global_metrics, per_organ_df)`.
    """
    global_metrics = compute_counting_metrics(df["gt_count"].to_numpy(), df["pred_count"].to_numpy())
    per_organ_df = aggregate_metrics_by_organ(df)
    return global_metrics, per_organ_df
