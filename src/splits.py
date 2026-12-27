"""Strict match-level train / val / test splits and stability cohort helper.

Rules
-----
* Every split is done on ``match_id`` groups: all 10 players of a match always
  land in exactly one split (train, val or test).  No match can leak between
  splits.
* ``make_group_splits`` uses ``GroupShuffleSplit`` for the test holdout and
  ``StratifiedGroupKFold`` (match groups) for train/val.
* ``make_stability_eval`` builds the Split-Half cohort: players with the
  ``stability`` cohort flag and >= ``min_matches`` games, with each player's
  games chronologically split into even / odd halves.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedGroupKFold,
)

from .common import ML_LAB_ROOT
from .features import RANK_LABELS, resolve_player_rank

DEFAULT_PINNED_EVAL_PATH: Path = ML_LAB_ROOT / "configs" / "pinned_eval_ids.json"
DEFAULT_TEST_MATCHES: int = 1000
DEFAULT_VAL_MATCHES: int = 500
DEFAULT_MIN_TRAIN_MATCHES: int = 300
DEFAULT_STABILITY_MIN_MATCHES: int = 20
DEFAULT_STABILITY_MIN_PLAYERS: int = 10
TIER_LABELS: tuple[str, ...] = (
    "IRON",
    "BRONZE",
    "SILVER",
    "GOLD",
    "PLATINUM",
    "EMERALD",
    "DIAMOND",
    "MASTER",
    "GRANDMASTER",
    "CHALLENGER",
)


class MissingCohortError(KeyError):
    """Raised when the stability cohort column cannot be found."""


@dataclass
class GroupSplit:
    """Positional row indices for a strict match-level holdout split."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def split_labels(self, n_rows: int | None = None) -> pd.Series:
        """Return a Series of 'train' / 'val' / 'test' by positional row."""
        size = int(max(self.train_idx.max(initial=-1), self.val_idx.max(initial=-1), self.test_idx.max(initial=-1)) + 1)
        if n_rows is not None:
            size = int(n_rows)
        labels = np.full(size, "", dtype=object)
        labels[self.train_idx] = "train"
        labels[self.val_idx] = "val"
        labels[self.test_idx] = "test"
        return pd.Series(labels, name="split")

    def summary(self) -> dict[str, Any]:
        data = dict(self.meta)
        data.update(
            {
                "n_train": int(len(self.train_idx)),
                "n_val": int(len(self.val_idx)),
                "n_test": int(len(self.test_idx)),
            }
        )
        return data


def _unique_non_null_groups(df: pd.DataFrame, group_col: str) -> np.ndarray:
    if group_col not in df.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame")
    if df.empty:
        raise ValueError("Cannot split an empty DataFrame")
    values = df[group_col]
    if values.isna().any():
        raise ValueError(f"Group column '{group_col}' contains missing values")
    return pd.unique(values.to_numpy())


def _factorize_labels(labels: pd.Series | np.ndarray) -> np.ndarray | None:
    series = pd.Series(labels)
    if series.notna().sum() < 2:
        return None
    if series.nunique(dropna=True) < 2:
        return None
    mode = series.mode(dropna=True)
    fill = mode.iloc[0] if len(mode) else 0
    series = series.fillna(fill)
    codes, uniques = pd.factorize(series, sort=True)
    if len(uniques) < 2:
        return None
    return codes.astype(int)


def _stratify_labels(
    df: pd.DataFrame,
    target_col: str | None = "win",
    rank_col: str | None = None,
) -> np.ndarray | None:
    """Pick a stratification label for StratifiedGroupKFold.

    Preference: binary target (win) -> rank quartiles -> None (caller falls
    back to a plain grouped split).
    """
    if target_col and target_col in df.columns:
        target = pd.to_numeric(df[target_col], errors="coerce")
        valid = target.notna()
        if valid.sum() >= 2 and target[valid].nunique() >= 2:
            labels = _factorize_labels(target)
            if labels is not None:
                return labels
    try:
        rank = resolve_player_rank(df, rank_col)
    except KeyError:
        rank = pd.Series(np.nan, index=df.index)
    if rank.notna().sum() >= 4 and rank.nunique(dropna=True) >= 2:
        filled = rank.fillna(rank.median())
        try:
            binned = pd.qcut(filled, q=min(4, int(filled.nunique())), duplicates="drop")
        except ValueError:
            binned = filled.astype(int)
        labels = _factorize_labels(binned)
        if labels is not None:
            return labels
    return None


def make_group_splits(
    df: pd.DataFrame,
    *,
    group_col: str = "match_id",
    target_col: str | None = "win",
    test_size: float = 0.2,
    val_size: float = 0.25,
    seed: int = 42,
    stratify: bool = True,
    n_val_folds: int | None = None,
    rank_col: str | None = None,
    max_train_matches: int | None = None,
    tier_col: str | None = None,
) -> GroupSplit:
    """Create a strict match-level train / val / test split.

    Parameters
    ----------
    test_size:
        Share of all match groups assigned to *test* (via GroupShuffleSplit).
    val_size:
        Share of the remaining dev match groups assigned to *val*.  Train/val
        are produced with ``StratifiedGroupKFold`` using ``n_val_folds`` folds
        (by default ``round(1 / val_size)`` clamped to [2, n_dev_groups]).
    stratify:
        Use StratifiedGroupKFold for train/val (test holdout is always a plain
        GroupShuffleSplit over match groups).
    """
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    if not (0.0 < val_size < 1.0):
        raise ValueError(f"val_size must be in (0, 1), got {val_size}")
    groups = _unique_non_null_groups(df, group_col)
    n_groups = len(groups)
    if n_groups < 4:
        raise ValueError(f"Need at least 4 match groups for train/val/test, got {n_groups}")

    # --- Stage 1: hold out test matches strictly by group -----------------
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=int(seed))
    dev_pos, test_pos = next(gss.split(groups.reshape(-1, 1), groups=groups))
    dev_groups = groups[dev_pos]
    test_groups = groups[test_pos]
    if len(dev_groups) < 2 or len(test_groups) < 1:
        raise ValueError("Not enough match groups for the requested test_size")

    # --- Stage 2: train/val on dev groups with StratifiedGroupKFold ------
    dev_mask = df[group_col].isin(dev_groups).to_numpy()
    dev_rows = np.flatnonzero(dev_mask)
    dev_df = df.iloc[dev_rows]
    dev_unique_groups = len(np.unique(dev_df[group_col].to_numpy()))

    if n_val_folds is None:
        n_val_folds = max(2, int(round(1.0 / float(val_size))))
    n_val_folds = int(min(max(2, n_val_folds), dev_unique_groups))

    train_rows: np.ndarray | None = None
    val_rows: np.ndarray | None = None
    method = "stratified_group_kfold"
    labels = _stratify_labels(dev_df, target_col, rank_col) if stratify else None

    if labels is not None and n_val_folds >= 2:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sgkf = StratifiedGroupKFold(
                    n_splits=n_val_folds, shuffle=True, random_state=int(seed)
                )
                folds = list(
                    sgkf.split(
                        dev_df,
                        labels,
                        groups=dev_df[group_col].to_numpy(),
                    )
                )
            for tr_rel, va_rel in folds:
                if len(tr_rel) > 0 and len(va_rel) > 0:
                    train_rows = dev_rows[np.sort(tr_rel)]
                    val_rows = dev_rows[np.sort(va_rel)]
                    break
        except ValueError:
            train_rows = None
            val_rows = None

    if train_rows is None or val_rows is None:
        method = "group_shuffle_split"
        dev_gss = GroupShuffleSplit(
            n_splits=1, test_size=float(val_size), random_state=int(seed) + 1
        )
        tr_g, va_g = next(
            dev_gss.split(dev_groups.reshape(-1, 1), groups=dev_groups)
        )
        train_group_set = set(dev_groups[tr_g].tolist())
        val_group_set = set(dev_groups[va_g].tolist())
        dev_group_values = dev_df[group_col].to_numpy()
        train_rows = dev_rows[np.isin(dev_group_values, list(train_group_set))]
        val_rows = dev_rows[np.isin(dev_group_values, list(val_group_set))]

    test_rows = np.flatnonzero(df[group_col].isin(test_groups).to_numpy())
    split = GroupSplit(
        train_idx=np.sort(np.asarray(train_rows, dtype=int)),
        val_idx=np.sort(np.asarray(val_rows, dtype=int)),
        test_idx=np.sort(np.asarray(test_rows, dtype=int)),
        meta={
            "seed": int(seed),
            "group_col": group_col,
            "test_size": float(test_size),
            "val_size": float(val_size),
            "stratify": bool(stratify),
            "n_val_folds": int(n_val_folds),
            "method": method,
            "n_rows": int(len(df)),
            "n_groups": int(n_groups),
        },
    )
    assert_group_disjoint(split, df, group_col=group_col)
    split.meta.update(
        {
            "n_train_groups": int(df.iloc[split.train_idx][group_col].nunique()),
            "n_val_groups": int(df.iloc[split.val_idx][group_col].nunique()),
            "n_test_groups": int(df.iloc[split.test_idx][group_col].nunique()),
        }
    )
    if max_train_matches is not None:
        available_train = sorted(
            df.iloc[split.train_idx][group_col].astype(str).unique().tolist()
        )
        selected, info = _select_train_matches(
            df,
            available_train,
            int(max_train_matches),
            seed=int(seed) + 2,
            group_col=group_col,
            tier_col=tier_col,
        )
        train_row_mask = df[group_col].astype(str).isin(set(selected)).to_numpy()
        split.train_idx = np.flatnonzero(train_row_mask)
        split.meta.update(info)
        split.meta["n_train_groups"] = int(len(selected))
        split.meta["n_train"] = int(len(split.train_idx))
    return split


def make_group_kfold(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
    group_col: str = "match_id",
    target_col: str | None = "win",
    seed: int = 42,
    stratify: bool = True,
    rank_col: str | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ``[(train_idx, val_idx), ...]`` grouped strictly by *group_col*.

    Uses ``StratifiedGroupKFold`` (match groups) and falls back to GroupKFold
    when no usable stratification label exists.
    """
    groups = _unique_non_null_groups(df, group_col)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if len(groups) < n_splits:
        raise ValueError(f"Need at least {n_splits} groups, got {len(groups)}")
    labels = _stratify_labels(df, target_col, rank_col) if stratify else None
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    if labels is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                splitter = StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True, random_state=int(seed)
                )
                raw = list(
                    splitter.split(df, labels, groups=df[group_col].to_numpy())
                )
            folds = [
                (np.sort(np.asarray(tr, dtype=int)), np.sort(np.asarray(va, dtype=int)))
                for tr, va in raw
            ]
        except ValueError:
            folds = []
    if not folds:
        splitter = GroupKFold(n_splits=n_splits)
        folds = [
            (np.sort(np.asarray(tr, dtype=int)), np.sort(np.asarray(va, dtype=int)))
            for tr, va in splitter.split(df, groups=df[group_col].to_numpy())
        ]
    # Validate disjointness for every fold.
    all_index = np.arange(len(df))
    for train_idx, val_idx in folds:
        train_groups = set(df.iloc[train_idx][group_col].tolist())
        val_groups = set(df.iloc[val_idx][group_col].tolist())
        overlap = train_groups & val_groups
        if overlap:
            raise AssertionError(
                f"Group leakage in k-fold: {len(overlap)} overlapping {group_col} values"
            )
        if len(np.union1d(train_idx, val_idx)) != len(all_index):
            raise AssertionError("K-fold does not cover all rows")
    return folds


def assert_group_disjoint(
    split: GroupSplit | Mapping[str, Sequence[int]],
    df: pd.DataFrame,
    *,
    group_col: str = "match_id",
    check_complete: bool = True,
) -> dict[str, int]:
    """Raise AssertionError if train/val/test share any group or row.

    Accepts a :class:`GroupSplit` or a mapping with keys train_idx/val_idx/
    test_idx.  Returns a small summary dict on success.
    """
    if group_col not in df.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame")
    if isinstance(split, GroupSplit):
        arrays = {
            "train": np.asarray(split.train_idx, dtype=int),
            "val": np.asarray(split.val_idx, dtype=int),
            "test": np.asarray(split.test_idx, dtype=int),
        }
    else:
        arrays = {
            "train": np.asarray(split["train_idx"], dtype=int),
            "val": np.asarray(split["val_idx"], dtype=int),
            "test": np.asarray(split["test_idx"], dtype=int),
        }
    for name, idx in arrays.items():
        if idx.size == 0:
            raise AssertionError(f"Split '{name}' is empty")
        if idx.min() < 0 or idx.max() >= len(df):
            raise AssertionError(f"Split '{name}' contains out-of-range row indices")

    group_sets = {
        name: set(df.iloc[idx][group_col].tolist()) for name, idx in arrays.items()
    }
    names = list(arrays)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left, right = names[i], names[j]
            overlap = group_sets[left] & group_sets[right]
            if overlap:
                sample = sorted(map(str, overlap))[:5]
                raise AssertionError(
                    f"Group leakage: {left} and {right} share "
                    f"{len(overlap)} {group_col} value(s): {sample}"
                )

    combined = np.concatenate([arrays[name] for name in names])
    if len(combined) != len(np.unique(combined)):
        raise AssertionError("Some rows are assigned to more than one split")
    if check_complete and len(combined) != len(df):
        missing = len(df) - len(combined)
        raise AssertionError(f"{missing} rows are not covered by any split")
    return {
        "n_train_groups": len(group_sets["train"]),
        "n_val_groups": len(group_sets["val"]),
        "n_test_groups": len(group_sets["test"]),
        "n_train_rows": int(arrays["train"].size),
        "n_val_rows": int(arrays["val"].size),
        "n_test_rows": int(arrays["test"].size),
    }


# Backwards/readability alias
validate_group_split = assert_group_disjoint


# ---------------------------------------------------------------------------
# Stability cohort (Split-Half evaluation)
# ---------------------------------------------------------------------------

_COHORT_CANDIDATES: tuple[str, ...] = (
    "cohort",
    "stability_cohort",
    "is_stability_cohort",
    "player_cohort",
    "is_stability",
    "stability",
)


def _resolve_cohort_column(df: pd.DataFrame, cohort_col: str | None = None) -> str | None:
    if cohort_col is not None:
        if cohort_col not in df.columns:
            raise MissingCohortError(f"Cohort column '{cohort_col}' not found in DataFrame")
        return cohort_col
    return next((c for c in _COHORT_CANDIDATES if c in df.columns), None)


def _cohort_mask(series: pd.Series, cohort_value: Any = "stability") -> pd.Series:
    target = str(cohort_value).strip().lower()
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.dropna().isin([0, 1]).all():
            return numeric.fillna(0).astype(int).eq(1)
        return numeric.fillna(0).astype(float).eq(float(target)) if target.replace(".", "", 1).lstrip("-").isdigit() else numeric.fillna(0).eq(1)
    text = series.astype("string").str.strip().str.lower()
    mask = text.eq(target)
    if target in {"stability", "stable"}:
        mask = mask | text.isin(["true", "1", "yes", "y", "stable", "stability"])
    return mask.fillna(False).astype(bool)


@dataclass
class StabilityEvalSplit:
    """Per-player even/odd match assignment for Split-Half stability."""

    rows: pd.DataFrame
    player_ids: list[Any] = field(default_factory=list)
    player_game_counts: pd.Series = field(
        default_factory=lambda: pd.Series(dtype="int64")
    )
    min_matches: int = 25

    @property
    def even(self) -> pd.DataFrame:
        return self.rows[self.rows["parity"] == "even"]

    @property
    def odd(self) -> pd.DataFrame:
        return self.rows[self.rows["parity"] == "odd"]

    @property
    def even_index(self) -> np.ndarray:
        return self.even["row_index"].to_numpy()

    @property
    def odd_index(self) -> np.ndarray:
        return self.odd["row_index"].to_numpy()

    def summary(self) -> dict[str, Any]:
        return {
            "n_players": int(len(self.player_ids)),
            "n_rows": int(len(self.rows)),
            "n_even": int((self.rows["parity"] == "even").sum()) if len(self.rows) else 0,
            "n_odd": int((self.rows["parity"] == "odd").sum()) if len(self.rows) else 0,
            "min_matches": int(self.min_matches),
            "min_games_per_player": int(self.player_game_counts.min())
            if len(self.player_game_counts)
            else 0,
            "max_games_per_player": int(self.player_game_counts.max())
            if len(self.player_game_counts)
            else 0,
        }


_EMPTY_STABILITY_COLUMNS = [
    "row_index",
    "row_pos",
    "player_id",
    "match_id",
    "game_order",
    "parity",
    "match_time",
]


def make_stability_eval(
    df: pd.DataFrame,
    *,
    min_matches: int = 25,
    cohort_col: str | None = None,
    cohort_value: Any = "stability",
    player_col: str = "player_id",
    match_col: str = "match_id",
    time_col: str = "game_start_timestamp",
    allow_missing_cohort: bool = False,
) -> StabilityEvalSplit:
    """Select stability-cohort players with >= *min_matches* games.

    Each player's games are sorted chronologically (by *time_col*, then
    *match_col*); game positions 1,3,5,... are ``even`` and 2,4,6,... are
    ``odd``.  A player needs at least *min_matches* distinct matches to enter
    the cohort.
    """
    if player_col not in df.columns:
        raise KeyError(f"Player column '{player_col}' not found in DataFrame")
    if match_col not in df.columns:
        raise KeyError(f"Match column '{match_col}' not found in DataFrame")
    resolved_cohort = _resolve_cohort_column(df, cohort_col)
    if resolved_cohort is None:
        if allow_missing_cohort:
            empty = pd.DataFrame(columns=_EMPTY_STABILITY_COLUMNS)
            return StabilityEvalSplit(rows=empty, min_matches=int(min_matches))
        raise MissingCohortError(
            "No stability cohort column found. Expected one of "
            f"{_COHORT_CANDIDATES} or pass cohort_col explicitly."
        )
    mask = _cohort_mask(df[resolved_cohort], cohort_value)
    positions = np.flatnonzero(mask.to_numpy())
    if positions.size == 0:
        empty = pd.DataFrame(columns=_EMPTY_STABILITY_COLUMNS)
        return StabilityEvalSplit(rows=empty, min_matches=int(min_matches))

    work = df.iloc[positions].copy()
    work["_row_pos"] = positions
    work = work[work[player_col].notna() & work[match_col].notna()]
    # One row per (player, match); keep first occurrence in original order.
    work = work.drop_duplicates(subset=[player_col, match_col], keep="first")
    if work.empty:
        empty = pd.DataFrame(columns=_EMPTY_STABILITY_COLUMNS)
        return StabilityEvalSplit(rows=empty, min_matches=int(min_matches))

    counts = work.groupby(player_col, sort=False)[match_col].nunique()
    eligible = counts[counts >= int(min_matches)].index
    if len(eligible) == 0:
        empty = pd.DataFrame(columns=_EMPTY_STABILITY_COLUMNS)
        return StabilityEvalSplit(rows=empty, min_matches=int(min_matches))
    work = work[work[player_col].isin(eligible)].copy()
    work["_orig_order"] = np.arange(len(work))

    has_time = (
        time_col in work.columns
        and work[time_col].notna().any()
        and not work[time_col].isna().all()
    )
    sort_cols = [player_col]
    if has_time:
        # Sort NaT last within each player using a temporary helper.
        work["_time_sort"] = pd.to_datetime(work[time_col], errors="coerce", utc=True)
        work["_time_isna"] = work["_time_sort"].isna()
        sort_cols += ["_time_isna", "_time_sort"]
    sort_cols += [match_col, "_orig_order"]
    work = work.sort_values(sort_cols, kind="mergesort")

    game_order = work.groupby(player_col, sort=False).cumcount().astype(int)
    parity = np.where(game_order.to_numpy() % 2 == 0, "even", "odd")

    rows = pd.DataFrame(
        {
            "row_index": work.index.to_numpy(),
            "row_pos": work["_row_pos"].to_numpy(dtype=int),
            "player_id": work[player_col].to_numpy(),
            "match_id": work[match_col].to_numpy(),
            "game_order": game_order.to_numpy(dtype=int),
            "parity": parity,
            "match_time": work[time_col].to_numpy() if time_col in work.columns else pd.NaT,
        }
    ).reset_index(drop=True)
    eligible_counts = counts.loc[sorted(eligible, key=str)].astype(int)
    return StabilityEvalSplit(
        rows=rows,
        player_ids=list(eligible_counts.index),
        player_game_counts=eligible_counts.rename("games"),
        min_matches=int(min_matches),
    )

# ---------------------------------------------------------------------------
# Pinned Eval Set (frozen exam) & scaling-friendly train subsampling
# ---------------------------------------------------------------------------


class PinnedEvalError(ValueError):
    """Base error for pinned exam configuration problems."""


class InsufficientStratifiedMatchesError(PinnedEvalError):
    """Raised when there are not enough stratified matches to pin the exam."""


class PinnedEvalMissingError(PinnedEvalError):
    """Raised when an already pinned match_id is absent from the dataset."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_tier(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            number = int(round(float(value)))
        except (TypeError, ValueError):
            return None
        return RANK_LABELS.get(number, "UNKNOWN").upper()
    text = str(value).strip().upper()
    if not text or text in {"NAN", "NONE", "<NA>", "UNKNOWN"}:
        return None
    return text


def _match_tier_map(
    df: pd.DataFrame,
    match_col: str = "match_id",
    tier_col: str | None = None,
) -> pd.Series:
    """Return one normalized tier label per match_id (index = match_id str)."""
    work = pd.DataFrame({"match_id": df[match_col].astype(str).to_numpy()})
    raw_tier: pd.Series | None = None
    if tier_col is not None and tier_col in df.columns:
        raw_tier = df[tier_col]
    else:
        candidates = [tier_col] if tier_col else []
        candidates += ["tier_label", "seed_tier", "tier"]
        for candidate in candidates:
            if candidate and candidate in df.columns and df[candidate].notna().any():
                raw_tier = df[candidate]
                break
        if raw_tier is None:
            try:
                resolved = resolve_player_rank(df, None)
                raw_tier = pd.Series(np.asarray(resolved), index=df.index)
            except (KeyError, ValueError):
                raw_tier = None
    if raw_tier is None:
        work["tier"] = "UNKNOWN"
    else:
        normalized = [_normalize_tier(v) for v in raw_tier.to_numpy()]
        work["tier"] = [v if v is not None else "UNKNOWN" for v in normalized]
    result = work.groupby("match_id", sort=False)["tier"].first()
    return result


def _select_stratified_match_ids(
    match_ids: Sequence[Any],
    tier_by_match: Mapping[str, str] | pd.Series,
    n: int,
    *,
    seed: int = 42,
) -> list[str]:
    """Select exactly *n* match ids balanced (uniformly) across tier labels."""
    n = int(n)
    if n < 0:
        raise ValueError("n must be >= 0")
    unique_ids = sorted({str(m) for m in match_ids})
    if n == 0:
        return []
    if n > len(unique_ids):
        raise ValueError(
            f"Cannot select {n} matches: only {len(unique_ids)} available"
        )
    tier_lookup = (
        tier_by_match.to_dict()
        if isinstance(tier_by_match, pd.Series)
        else dict(tier_by_match)
    )
    pools: dict[str, list[str]] = {}
    for match_id in unique_ids:
        tier = str(tier_lookup.get(match_id, "UNKNOWN") or "UNKNOWN").upper()
        pools.setdefault(tier, []).append(match_id)

    rng = np.random.default_rng(int(seed))
    tiers = sorted(pools)
    for tier in tiers:
        rng.shuffle(pools[tier])

    capacities = {tier: len(pools[tier]) for tier in tiers}
    quotas = {tier: 0 for tier in tiers}
    remaining = n
    while remaining > 0:
        active = [tier for tier in tiers if quotas[tier] < capacities[tier]]
        if not active:
            break
        share = remaining // len(active)
        if share == 0:
            order = list(active)
            rng.shuffle(order)
            for tier in order[:remaining]:
                quotas[tier] += 1
            remaining = 0
            break
        for tier in active:
            take = min(share, capacities[tier] - quotas[tier])
            quotas[tier] += take
            remaining -= take

    selected: list[str] = []
    for tier in tiers:
        selected.extend(pools[tier][: quotas[tier]])
    if len(selected) != n:
        # Should never happen because n <= len(unique_ids), but keep explicit.
        selected = selected[:n]
    return sorted(selected)


def _select_train_matches(
    df: pd.DataFrame,
    available_match_ids: Sequence[Any],
    requested: int,
    *,
    seed: int,
    group_col: str = "match_id",
    tier_col: str | None = None,
) -> tuple[list[str], dict[str, Any]]:
    requested = int(requested)
    if requested <= 0:
        raise ValueError(f"max_train_matches must be > 0, got {requested}")
    available_ids = sorted({str(m) for m in available_match_ids})
    available_count = len(available_ids)
    info: dict[str, Any] = {
        "n_train_available_matches": int(available_count),
        "max_train_matches": int(requested),
        "n_train_requested_matches": int(requested),
    }
    if available_count == 0:
        info.update(
            {
                "n_train_matches": 0,
                "n_train_selected_matches": 0,
                "train_subsample_applied": False,
                "train_subsample_skipped": True,
                "train_subsample_reason": "no_available_train_matches",
            }
        )
        return [], info
    if requested > available_count:
        selected = available_ids
        info.update(
            {
                "n_train_matches": available_count,
                "n_train_selected_matches": available_count,
                "train_subsample_applied": False,
                "train_subsample_skipped": True,
                "train_subsample_reason": "requested_exceeds_available",
            }
        )
        return selected, info
    if requested == available_count:
        info.update(
            {
                "n_train_matches": available_count,
                "n_train_selected_matches": available_count,
                "train_subsample_applied": False,
                "train_subsample_skipped": False,
                "train_subsample_reason": "requested_equals_available",
            }
        )
        return available_ids, info
    tier_map = _match_tier_map(df, group_col, tier_col)
    selected = _select_stratified_match_ids(
        available_ids, tier_map, requested, seed=int(seed)
    )
    info.update(
        {
            "n_train_matches": int(len(selected)),
            "n_train_selected_matches": int(len(selected)),
            "train_subsample_applied": True,
            "train_subsample_skipped": False,
            "train_subsample_reason": None,
        }
    )
    return selected, info


def load_pinned_eval_ids(path: str | Path | None = None) -> dict[str, Any] | None:
    """Load configs/pinned_eval_ids.json (returns None when absent)."""
    p = Path(path) if path is not None else DEFAULT_PINNED_EVAL_PATH
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PinnedEvalError(f"Pinned eval file is not a JSON object: {p}")
    for key in ("test_match_ids", "val_match_ids", "stability_match_ids"):
        values = data.get(key)
        if values is None:
            data[key] = []
        elif not isinstance(values, list):
            raise PinnedEvalError(f"'{key}' must be a list in {p}")
        else:
            data[key] = [str(v) for v in values]
    return data


def save_pinned_eval_ids(
    data: Mapping[str, Any], path: str | Path | None = None
) -> Path:
    """Atomically write pinned_eval_ids.json."""
    p = Path(path) if path is not None else DEFAULT_PINNED_EVAL_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    for key in ("test_match_ids", "val_match_ids", "stability_match_ids"):
        payload[key] = [str(v) for v in payload.get(key, [])]
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(tmp, p)
    return p


@dataclass
class PinnedSplit:
    """Pinned exam split: frozen test/val/stability + growing train pool.

    ``excluded_stability_idx`` contains stability-cohort rows that are *not*
    part of the pinned stability exam (e.g. players with < min_matches games).
    They are held out from train as well, so no stability-cohort match can
    ever leak into the training pool.
    """

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    stability_idx: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    meta: dict[str, Any] = field(default_factory=dict)
    excluded_stability_idx: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=int)
    )

    def split_labels(self, n_rows: int | None = None) -> pd.Series:
        indices = [
            self.train_idx,
            self.val_idx,
            self.test_idx,
            self.stability_idx,
            self.excluded_stability_idx,
        ]
        size = int(max((int(np.max(a)) if len(a) else -1) for a in indices) + 1)
        if n_rows is not None:
            size = int(n_rows)
        labels = np.full(size, "unused", dtype=object)
        labels[self.train_idx] = "train"
        labels[self.val_idx] = "val"
        labels[self.test_idx] = "test"
        labels[self.stability_idx] = "stability"
        labels[self.excluded_stability_idx] = "stability_excluded"
        return pd.Series(labels, name="split")

    def summary(self) -> dict[str, Any]:
        data = dict(self.meta)
        data.update(
            {
                "n_train": int(len(self.train_idx)),
                "n_val": int(len(self.val_idx)),
                "n_test": int(len(self.test_idx)),
                "n_stability": int(len(self.stability_idx)),
                "n_stability_excluded": int(len(self.excluded_stability_idx)),
            }
        )
        return data


def _stability_cohort_info(
    df: pd.DataFrame,
    *,
    cohort_col: str | None = None,
    player_col: str = "player_id",
    match_col: str = "match_id",
    min_matches: int = DEFAULT_STABILITY_MIN_MATCHES,
    min_players: int = DEFAULT_STABILITY_MIN_PLAYERS,
) -> dict[str, Any]:
    """Compute stability mask, eligible players and their match ids."""
    resolved_cohort = _resolve_cohort_column(df, cohort_col)
    if resolved_cohort is None:
        stability_mask = pd.Series(False, index=df.index)
    else:
        stability_mask = _cohort_mask(df[resolved_cohort], "stability").reindex(df.index).fillna(False)
    if player_col not in df.columns or match_col not in df.columns:
        return {
            "mask": stability_mask,
            "resolved_cohort": resolved_cohort,
            "eligible_players": [],
            "match_ids": [],
            "counts": pd.Series(dtype="int64"),
            "ready": False,
        }
    work = df.loc[
        stability_mask.to_numpy()
        & df[player_col].notna().to_numpy()
        & df[match_col].notna().to_numpy(),
        [player_col, match_col],
    ]
    if work.empty:
        empty_counts = pd.Series(dtype="int64")
        return {
            "mask": stability_mask,
            "resolved_cohort": resolved_cohort,
            "eligible_players": [],
            "match_ids": [],
            "counts": empty_counts,
            "ready": False,
        }
    dedup = work.drop_duplicates(subset=[player_col, match_col], keep="first")
    counts = dedup.groupby(player_col, sort=True)[match_col].nunique()
    eligible = counts[counts >= int(min_matches)].index.tolist()
    ready = len(eligible) >= int(min_players)
    if ready:
        eligible_set = set(eligible)
        match_ids = sorted(
            {
                str(m)
                for p, m in zip(dedup[player_col].tolist(), dedup[match_col].tolist())
                if p in eligible_set
            }
        )
    else:
        match_ids = []
    return {
        "mask": stability_mask,
        "resolved_cohort": resolved_cohort,
        "eligible_players": [str(p) for p in eligible],
        "match_ids": match_ids,
        "counts": counts,
        "ready": bool(ready),
    }


def make_pinned_splits(
    df: pd.DataFrame,
    *,
    pinned_path: str | Path | None = None,
    seed: int = 42,
    test_matches: int = DEFAULT_TEST_MATCHES,
    val_matches: int = DEFAULT_VAL_MATCHES,
    min_train_matches: int = DEFAULT_MIN_TRAIN_MATCHES,
    max_train_matches: int | None = None,
    stability_min_matches: int = DEFAULT_STABILITY_MIN_MATCHES,
    stability_min_players: int = DEFAULT_STABILITY_MIN_PLAYERS,
    group_col: str = "match_id",
    cohort_col: str | None = None,
    player_col: str = "player_id",
    tier_col: str | None = "tier_label",
    write_pinned: bool = True,
    refresh_stability_pin: bool = False,
) -> PinnedSplit:
    """Build train/val/test/stability split using a frozen Pinned Eval Set.

    * On first run: pins ``test_matches`` (1000) and ``val_matches`` (500)
      stratified-uniformly by ``tier_label`` from the ``stratified`` cohort and
      stores them in ``configs/pinned_eval_ids.json``.
    * ``stability`` is pinned once >= ``stability_min_players`` (10) players
      with >= ``stability_min_matches`` (20) games exist; if not ready, an
      empty list is stored and filled on a later snapshot WITHOUT touching the
      already frozen test/val ids.
    * ``refresh_stability_pin=True`` recomputes **only** the
      ``stability_match_ids`` block from the current snapshot (all stability-
      cohort players with >= min matches, minus test/val); frozen test/val ids
      are never modified.
    * Every non-pinned match that is not part of the stability cohort goes to
      train.  All stability-cohort matches (including unpinned matches of
      players with < min matches) are excluded from train.  Optional
      ``max_train_matches`` selects a tier-stratified train subset for
      scaling-curve steps.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Cannot make pinned splits on an empty DataFrame")
    if group_col not in df.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame")
    if df[group_col].isna().any():
        raise ValueError(f"Group column '{group_col}' contains missing values")
    test_matches = int(test_matches)
    val_matches = int(val_matches)
    min_train_matches = int(min_train_matches)
    if test_matches <= 0 or val_matches <= 0:
        raise ValueError("test_matches and val_matches must be > 0")
    if min_train_matches < 0:
        raise ValueError("min_train_matches must be >= 0")
    if max_train_matches is not None and int(max_train_matches) <= 0:
        raise ValueError("max_train_matches must be > 0")

    path = Path(pinned_path) if pinned_path is not None else DEFAULT_PINNED_EVAL_PATH
    match_series = df[group_col].astype(str)
    all_match_ids = set(match_series.dropna().unique().tolist())
    tier_map = _match_tier_map(df, group_col, tier_col)

    stab_info = _stability_cohort_info(
        df,
        cohort_col=cohort_col,
        player_col=player_col,
        match_col=group_col,
        min_matches=stability_min_matches,
        min_players=stability_min_players,
    )
    stability_mask_rows = stab_info["mask"].fillna(False).astype(bool).to_numpy()
    stability_all_matches = set(match_series[stability_mask_rows].unique().tolist())
    stratified_ids = sorted(all_match_ids - stability_all_matches)

    pinned = load_pinned_eval_ids(path)
    pinned_created = False
    pinned_updated = False
    stability_filled_now = False
    stability_refreshed_now = False

    if pinned is None:
        required = test_matches + val_matches + min_train_matches
        if len(stratified_ids) < required:
            raise InsufficientStratifiedMatchesError(
                "Not enough stratified matches to freeze the Pinned Eval Set: "
                f"found {len(stratified_ids)}, need at least {required} "
                f"(test={test_matches} + val={val_matches} + "
                f"min_train={min_train_matches}). Wait for at least {required} "
                "stratified matches, or pass explicit overrides "
                "--test-matches / --val-matches for tests."
            )
        test_ids = _select_stratified_match_ids(
            stratified_ids, tier_map, test_matches, seed=int(seed)
        )
        remaining_ids = sorted(set(stratified_ids) - set(test_ids))
        val_ids = _select_stratified_match_ids(
            remaining_ids, tier_map, val_matches, seed=int(seed) + 1
        )
        if stab_info["ready"]:
            stability_ids = sorted(
                set(stab_info["match_ids"]) - set(test_ids) - set(val_ids)
            )
        else:
            stability_ids = []
        now = _utc_now_iso()
        pinned = {
            "version": 1,
            "created_at": now,
            "updated_at": now,
            "seed": int(seed),
            "targets": {
                "test_matches": int(test_matches),
                "val_matches": int(val_matches),
                "min_train_matches": int(min_train_matches),
                "stability_min_matches": int(stability_min_matches),
                "stability_min_players": int(stability_min_players),
            },
            "test_match_ids": sorted(test_ids),
            "val_match_ids": sorted(val_ids),
            "stability_match_ids": sorted(stability_ids),
        }
        if stability_ids:
            pinned["stability_filled_at"] = now
        if write_pinned:
            save_pinned_eval_ids(pinned, path)
        pinned_created = True
    else:
        test_ids = sorted({str(v) for v in pinned.get("test_match_ids", [])})
        val_ids = sorted({str(v) for v in pinned.get("val_match_ids", [])})
        stability_ids = sorted({str(v) for v in pinned.get("stability_match_ids", [])})
        if not test_ids or not val_ids:
            raise PinnedEvalError(
                f"Pinned eval file has empty test/val ids: {path}"
            )

        # Never allow overlap between frozen stability and test/val.
        overlap = set(stability_ids) & (set(test_ids) | set(val_ids))
        if overlap:
            stability_ids = sorted(set(stability_ids) - overlap)
            pinned["stability_match_ids"] = stability_ids
            pinned["updated_at"] = _utc_now_iso()
            pinned_updated = True

        # Explicit refresh of ONLY the stability block (test/val stay frozen).
        if refresh_stability_pin:
            if stab_info["ready"]:
                refreshed = sorted(
                    set(stab_info["match_ids"]) - set(test_ids) - set(val_ids)
                )
            else:
                refreshed = []
            if refreshed != stability_ids:
                stability_ids = refreshed
                now = _utc_now_iso()
                pinned["stability_match_ids"] = stability_ids
                pinned["stability_refreshed_at"] = now
                if stability_ids:
                    pinned.setdefault("stability_filled_at", now)
                pinned["updated_at"] = now
                pinned_updated = True
                stability_refreshed_now = True

        all_frozen = set(test_ids) | set(val_ids) | set(stability_ids)
        missing = sorted(all_frozen - all_match_ids)
        if missing:
            raise PinnedEvalMissingError(
                f"{len(missing)} pinned eval match_id(s) are absent from the "
                f"current dataset (e.g. {missing[:5]}). Cannot silently drop "
                "frozen exam matches."
            )

        # One-time fill of the stability exam on a later snapshot.
        if not stability_ids and stab_info["ready"] and not refresh_stability_pin:
            fill = sorted(
                set(stab_info["match_ids"]) - set(test_ids) - set(val_ids)
            )
            if fill:
                stability_ids = fill
                pinned["stability_match_ids"] = stability_ids
                now = _utc_now_iso()
                pinned["stability_filled_at"] = now
                pinned["updated_at"] = now
                pinned_updated = True
                stability_filled_now = True

        if pinned_updated and write_pinned:
            # test_match_ids / val_match_ids are intentionally left untouched.
            save_pinned_eval_ids(pinned, path)

    test_set, val_set, stability_set = (
        set(test_ids),
        set(val_ids),
        set(stability_ids),
    )
    test_mask = match_series.isin(test_set).to_numpy()
    val_mask = match_series.isin(val_set).to_numpy()
    stability_mask = match_series.isin(stability_set).to_numpy()
    eval_mask = test_mask | val_mask | stability_mask
    # Isolation of the ENTIRE stability cohort: not just pinned >=min_matches
    # players, but also matches of stability players with fewer games.
    stability_cohort_mask = match_series.isin(stability_all_matches).to_numpy()
    train_available_mask = (~eval_mask) & (~stability_cohort_mask)
    excluded_stability_mask = stability_cohort_mask & (~eval_mask)
    available_train_ids = sorted(match_series[train_available_mask].unique().tolist())

    if max_train_matches is None:
        train_mask = train_available_mask
        train_info: dict[str, Any] = {
            "n_train_available_matches": int(len(available_train_ids)),
            "max_train_matches": None,
            "n_train_matches": int(len(available_train_ids)),
            "n_train_selected_matches": int(len(available_train_ids)),
            "train_subsample_applied": False,
            "train_subsample_skipped": False,
            "train_subsample_reason": None,
        }
    else:
        selected_train, train_info = _select_train_matches(
            df,
            available_train_ids,
            int(max_train_matches),
            seed=int(seed) + 2,
            group_col=group_col,
            tier_col=tier_col,
        )
        selected_set = set(selected_train)
        train_mask = match_series.isin(selected_set).to_numpy()

    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    test_idx = np.flatnonzero(test_mask)
    stability_idx = np.flatnonzero(stability_mask)
    excluded_stability_idx = np.flatnonzero(excluded_stability_mask)

    # Count players actually evaluable in the pinned stability set.
    n_stability_players = 0
    n_stability_matches = int(len(set(match_series[stability_mask].unique())))
    if stability_idx.size:
        stab_sub = df.loc[stability_mask]
        stab_info_pinned = _stability_cohort_info(
            stab_sub,
            cohort_col=cohort_col,
            player_col=player_col,
            match_col=group_col,
            min_matches=stability_min_matches,
            min_players=1,
        )
        n_stability_players = int(len(stab_info_pinned["eligible_players"]))

    meta: dict[str, Any] = {
        "method": "pinned_eval_set",
        "seed": int(seed),
        "group_col": group_col,
        "pinned_path": str(path),
        "stratified_matches": int(len(stratified_ids)),
        "stability_ready": bool(stab_info["ready"]),
        "stability_players_available": int(len(stab_info["eligible_players"])),
        "pinned_created": bool(pinned_created),
        "pinned_updated": bool(pinned_updated),
        "stability_filled_now": bool(stability_filled_now),
        "stability_refreshed_now": bool(stability_refreshed_now),
        "stability_cohort_matches_total": int(len(stability_all_matches)),
        "n_excluded_stability_matches": int(
            len(set(match_series[excluded_stability_mask].unique()))
        ),
        "n_train_matches": int(match_series[train_mask].nunique()),
        "n_val_matches": int(len(val_set)),
        "n_test_matches": int(len(test_set)),
        "n_stability_matches": n_stability_matches,
        "n_stability_players": int(n_stability_players),
        "n_train_rows": int(len(train_idx)),
        "n_val_rows": int(len(val_idx)),
        "n_test_rows": int(len(test_idx)),
        "n_stability_rows": int(len(stability_idx)),
        "n_stability_excluded_rows": int(len(excluded_stability_idx)),
        "tier_col": tier_col,
        "targets": {
            "test_matches": int(test_matches),
            "val_matches": int(val_matches),
            "min_train_matches": int(min_train_matches),
        },
        **train_info,
    }
    split = PinnedSplit(
        train_idx=np.sort(train_idx.astype(int)),
        val_idx=np.sort(val_idx.astype(int)),
        test_idx=np.sort(test_idx.astype(int)),
        stability_idx=np.sort(stability_idx.astype(int)),
        meta=meta,
        excluded_stability_idx=np.sort(excluded_stability_idx.astype(int)),
    )
    return split


# Friendly aliases for external scripts/tests.
make_pinned_group_splits = make_pinned_splits


def make_pinned_stability_eval(
    df: pd.DataFrame,
    pinned_stability_match_ids: Any,
    *,
    min_matches: int = DEFAULT_STABILITY_MIN_MATCHES,
    cohort_col: str | None = None,
    cohort_value: Any = "stability",
    player_col: str = "player_id",
    match_col: str = "match_id",
    time_col: str = "game_start_timestamp",
) -> StabilityEvalSplit:
    """Build Split-Half stability eval restricted to frozen stability matches."""
    if isinstance(pinned_stability_match_ids, PinnedSplit):
        ids = df.iloc[pinned_stability_match_ids.stability_idx][match_col].astype(str).unique().tolist() if len(pinned_stability_match_ids.stability_idx) else []
    else:
        ids = [str(v) for v in (pinned_stability_match_ids or [])]
    ids_set = set(ids)
    if not ids_set:
        return StabilityEvalSplit(
            rows=pd.DataFrame(columns=_EMPTY_STABILITY_COLUMNS),
            min_matches=int(min_matches),
        )
    mask = df[match_col].astype(str).isin(ids_set).to_numpy()
    sub = df.loc[mask]
    if sub.empty:
        return StabilityEvalSplit(
            rows=pd.DataFrame(columns=_EMPTY_STABILITY_COLUMNS),
            min_matches=int(min_matches),
        )
    return make_stability_eval(
        sub,
        min_matches=int(min_matches),
        cohort_col=cohort_col,
        cohort_value=cohort_value,
        player_col=player_col,
        match_col=match_col,
        time_col=time_col,
        allow_missing_cohort=True,
    )


def assert_pinned_disjoint(
    split: PinnedSplit | Mapping[str, Sequence[int]],
    df: pd.DataFrame,
    *,
    group_col: str = "match_id",
    check_complete: bool = True,
    allow_unassigned_train: bool | None = None,
) -> dict[str, int]:
    """Verify strict disjointness of train/val/test/stability match groups."""
    if group_col not in df.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame")
    if isinstance(split, PinnedSplit):
        arrays = {
            "train": np.asarray(split.train_idx, dtype=int),
            "val": np.asarray(split.val_idx, dtype=int),
            "test": np.asarray(split.test_idx, dtype=int),
            "stability": np.asarray(split.stability_idx, dtype=int),
            "excluded_stability": np.asarray(
                getattr(split, "excluded_stability_idx", []), dtype=int
            ),
        }
        meta = split.meta
    else:
        arrays = {
            "train": np.asarray(split.get("train_idx", []), dtype=int),
            "val": np.asarray(split.get("val_idx", []), dtype=int),
            "test": np.asarray(split.get("test_idx", []), dtype=int),
            "stability": np.asarray(split.get("stability_idx", []), dtype=int),
            "excluded_stability": np.asarray(
                split.get("excluded_stability_idx", []), dtype=int
            ),
        }
        meta = dict(split.get("meta", {})) if isinstance(split, Mapping) else {}
    for name in ("val", "test"):
        if arrays[name].size == 0:
            raise AssertionError(f"Split '{name}' is empty")
    for name, idx in arrays.items():
        if idx.size and (idx.min() < 0 or idx.max() >= len(df)):
            raise AssertionError(f"Split '{name}' contains out-of-range row indices")

    group_sets = {
        name: set(df.iloc[idx][group_col].astype(str).tolist())
        for name, idx in arrays.items()
        if idx.size
    }
    names = ["train", "val", "test", "stability", "excluded_stability"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left, right = names[i], names[j]
            overlap = group_sets.get(left, set()) & group_sets.get(right, set())
            if overlap:
                sample = sorted(map(str, overlap))[:5]
                raise AssertionError(
                    f"Group leakage: {left} and {right} share "
                    f"{len(overlap)} {group_col} value(s): {sample}"
                )
    non_empty_arrays = [arrays[name] for name in names if arrays[name].size]
    combined = np.concatenate(non_empty_arrays) if non_empty_arrays else np.array([], dtype=int)
    if len(combined) != len(np.unique(combined)):
        raise AssertionError("Some rows are assigned to more than one split")
    if allow_unassigned_train is None:
        allow_unassigned_train = bool(meta.get("train_subsample_applied", False))
    if check_complete and not allow_unassigned_train:
        if len(combined) != len(df):
            missing = len(df) - len(combined)
            raise AssertionError(f"{missing} rows are not covered by any split")
    return {
        "n_train_groups": len(group_sets.get("train", set())),
        "n_val_groups": len(group_sets.get("val", set())),
        "n_test_groups": len(group_sets.get("test", set())),
        "n_stability_groups": len(group_sets.get("stability", set())),
        "n_excluded_stability_groups": len(group_sets.get("excluded_stability", set())),
        "n_train_rows": int(arrays["train"].size),
        "n_val_rows": int(arrays["val"].size),
        "n_test_rows": int(arrays["test"].size),
        "n_stability_rows": int(arrays["stability"].size),
        "n_excluded_stability_rows": int(arrays["excluded_stability"].size),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .data import ensure_canonical, load_player_match
    from .common import format_metric

    parser = argparse.ArgumentParser(
        description="Build/verify the frozen Pinned Eval Set split."
    )
    parser.add_argument("--data", default=None, help="Path to player_match.parquet")
    parser.add_argument("--pinned-path", default=str(DEFAULT_PINNED_EVAL_PATH))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-matches", type=int, default=DEFAULT_TEST_MATCHES)
    parser.add_argument("--val-matches", type=int, default=DEFAULT_VAL_MATCHES)
    parser.add_argument("--min-train-matches", type=int, default=DEFAULT_MIN_TRAIN_MATCHES)
    parser.add_argument("--train-matches", type=int, default=None)
    parser.add_argument(
        "--refresh-stability-pin",
        action="store_true",
        help=(
            "Recompute ONLY stability_match_ids from the current snapshot "
            "(all stability-cohort players with >= stability_min_matches, "
            "minus frozen test/val). test/val IDs are never changed."
        ),
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    df = ensure_canonical(load_player_match(args.data))
    split = make_pinned_splits(
        df,
        pinned_path=args.pinned_path,
        seed=args.seed,
        test_matches=args.test_matches,
        val_matches=args.val_matches,
        min_train_matches=args.min_train_matches,
        max_train_matches=args.train_matches,
        refresh_stability_pin=args.refresh_stability_pin,
    )
    info = assert_pinned_disjoint(split, df)
    if not args.quiet:
        print(
            "Pinned split: "
            f"train={split.meta['n_train_matches']}m/{len(split.train_idx)}r, "
            f"val={split.meta['n_val_matches']}m/{len(split.val_idx)}r, "
            f"test={split.meta['n_test_matches']}m/{len(split.test_idx)}r, "
            f"stability={split.meta['n_stability_matches']}m/"
            f"{len(split.stability_idx)}r "
            f"(players={split.meta['n_stability_players']}) | "
            f"disjoint check OK: {info}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
