"""Role-centred (role Z-score) execution features for the Skill Head.

The normalisation statistics (mean/std per ``position``) are fitted **only on
the train rows** passed via ``train_mask`` and then applied unchanged to every
row, so eval/test/stability information never enters the transform.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

ROLE_Z_BASE_COLUMNS: tuple[str, ...] = (
    "cspm",
    "vision_per_m",
    "wards_cleared_per_m",
    "dpm",
    "deaths_per_30m",
    "lane_minions_first_10m",
)
ROLE_Z_FEATURES: tuple[str, ...] = tuple(f"{c}_role_z" for c in ROLE_Z_BASE_COLUMNS)


def role_z_name(column: str) -> str:
    return f"{column}_role_z"


def add_role_z_features(
    frame: pd.DataFrame,
    *,
    base_columns: Sequence[str] = ROLE_Z_BASE_COLUMNS,
    train_mask: Any = None,
    position_col: str = "position",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add ``<col>_role_z`` columns computed with per-role train statistics."""
    if position_col not in frame.columns:
        raise KeyError(f"position column '{position_col}' not found in DataFrame")
    if train_mask is None:
        raise ValueError("train_mask is required: role Z-score stats must be fitted on train only")
    mask = np.asarray(train_mask, dtype=bool)
    if len(mask) != len(frame):
        raise ValueError(
            f"train_mask length ({len(mask)}) does not match frame rows ({len(frame)})"
        )
    if not mask.any():
        raise ValueError("train_mask selects no rows")

    out = frame.copy()
    out.attrs.update(frame.attrs)
    positions = (
        pd.Series(out[position_col], index=out.index)
        .astype("string")
        .str.strip()
        .str.upper()
        .fillna("__MISSING__")
    )
    info: dict[str, Any] = {
        "method": "per_role_zscore_fit_on_train_only",
        "position_col": position_col,
        "base_columns": list(base_columns),
        "n_train_rows": int(mask.sum()),
        "stats": {},
    }
    unique_roles = sorted(str(v) for v in positions.dropna().unique())
    for column in base_columns:
        if column not in out.columns:
            raise KeyError(f"column '{column}' not found in DataFrame for role Z-score")
        values = pd.to_numeric(out[column], errors="coerce").astype(float)
        train_values = values.loc[mask]
        train_positions = positions.loc[mask]
        global_mean = (
            float(train_values.mean()) if train_values.notna().any() else 0.0
        )
        global_std = (
            float(train_values.std(ddof=0)) if train_values.notna().any() else 1.0
        )
        if not np.isfinite(global_std) or global_std <= 1e-12:
            global_std = 1.0
        z_values = pd.Series(np.nan, index=out.index, dtype="float64")
        col_stats: dict[str, dict[str, Any]] = {}
        for role in unique_roles:
            role_train_mask = train_positions.eq(role) & train_values.notna()
            n_train = int(role_train_mask.sum())
            if n_train >= 2:
                role_values = train_values.loc[role_train_mask]
                mean = float(role_values.mean())
                std = float(role_values.std(ddof=0))
                if not np.isfinite(std) or std <= 1e-12:
                    std = global_std
            else:
                mean, std = global_mean, global_std
            col_stats[role] = {
                "n_train": n_train,
                "mean": mean,
                "std": std,
            }
            role_rows = positions.eq(role)
            z_values.loc[role_rows] = (
                values.loc[role_rows] - mean
            ) / (std if abs(std) > 1e-12 else 1.0)
        col_stats["__global__"] = {
            "n_train": int(train_values.notna().sum()),
            "mean": global_mean,
            "std": global_std,
        }
        out[role_z_name(column)] = z_values
        info["stats"][column] = col_stats
    return out, info
