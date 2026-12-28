"""Unified Validation Harness for ANY player rating model.

The harness computes five metric groups for a model given its per-row ``score``
(ranking score) and optionally ``win_prob`` (probability of winning) and
``teacher_scores`` (for Student distillation):

1. Win prediction / calibration: ``win_roc_auc``, ``win_logloss``, ``win_brier``
2. Rank discrimination: ``rank_spearman``, ``adjacent_tier_auc``
3. Split-Half stability: ``split_half_r``, ``split_half_spearman``
4. Teammate independence: ``teammate_corr``
5. Teacher fidelity: ``teacher_fidelity_r2``, ``teacher_fidelity_spearman``

``evaluate_predictions`` computes the metrics; ``update_leaderboard`` upserts a
row into ``reports/leaderboard.csv``; ``ValidationHarness.run`` additionally
creates standard figures, stores the run through ``ExperimentTracker`` and
logs it to ``docs/EXPERIMENTS_LOG.md``.
"""

from __future__ import annotations

import os
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, roc_auc_score

from .common import (
    LEADERBOARD_PATH,
    ML_LAB_ROOT,
    format_metric,
    slugify,
    utc_now_iso,
)
from .features import RANK_LABELS, resolve_player_rank
from .splits import MissingCohortError, StabilityEvalSplit, make_stability_eval

# ---------------------------------------------------------------------------
# Metric schema
# ---------------------------------------------------------------------------

WIN_METRICS: tuple[str, ...] = ("win_roc_auc", "win_logloss", "win_brier")
RANK_METRICS: tuple[str, ...] = ("rank_spearman", "adjacent_tier_auc")
STABILITY_METRICS: tuple[str, ...] = ("split_half_r", "split_half_spearman")
STABILITY_DIAGNOSTIC_METRICS: tuple[str, ...] = (
    "within_player_win_auc",
    "within_player_on_role_win_auc",
    "within_player_score_std",
    "on_role_split_half_r",
    "on_role_split_half_spearman",
    "autofill_rate_pct",
    "autofill_score_delta",
)
INDEPENDENCE_METRICS: tuple[str, ...] = (
    "teammate_corr",
    "within_tier_teammate_corr",
)
FIDELITY_METRICS: tuple[str, ...] = (
    "teacher_fidelity_r2",
    "teacher_fidelity_spearman",
)

ALL_METRICS: tuple[str, ...] = (
    *WIN_METRICS,
    *RANK_METRICS,
    *STABILITY_METRICS,
    *STABILITY_DIAGNOSTIC_METRICS,
    *INDEPENDENCE_METRICS,
    *FIDELITY_METRICS,
)

METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "win": WIN_METRICS,
    "rank": RANK_METRICS,
    "stability": STABILITY_METRICS,
    "stability_diagnostics": STABILITY_DIAGNOSTIC_METRICS,
    "independence": INDEPENDENCE_METRICS,
    "fidelity": FIDELITY_METRICS,
}

METRIC_LABELS: dict[str, str] = {
    "win_roc_auc": "Win ROC-AUC",
    "win_logloss": "Win LogLoss",
    "win_brier": "Win Brier",
    "rank_spearman": "Rank Spearman ρ",
    "adjacent_tier_auc": "Adjacent-tier AUC",
    "split_half_r": "Split-Half Pearson r",
    "split_half_spearman": "Split-Half Spearman ρ",
    "within_player_win_auc": "Within-player win ROC-AUC",
    "within_player_on_role_win_auc": "Within-player on-role win ROC-AUC",
    "within_player_score_std": "Within-player score std",
    "on_role_split_half_r": "On-role Split-Half Pearson r",
    "on_role_split_half_spearman": "On-role Split-Half Spearman ρ",
    "autofill_rate_pct": "Autofill rate (%)",
    "autofill_score_delta": "Autofill score delta (off-role − main-role)",
    "teammate_corr": "Teammate corr (≈0 honest)",
    "within_tier_teammate_corr": "Within-tier teammate corr (≈0 honest)",
    "teacher_fidelity_r2": "Teacher fidelity R²",
    "teacher_fidelity_spearman": "Teacher fidelity Spearman ρ",
}

LEADERBOARD_COLUMNS: list[str] = [
    "timestamp",
    "run_id",
    "experiment_name",
    "model_name",
    "model_type",
    "data_source",
    "dataset_tag",
    "n_train_matches",
    "n_train_rows",
    "n_val_matches",
    "n_test_matches",
    "n_stability_players",
    "split_seed",
    "n_test",
    *ALL_METRICS,
    "note",
    "report_path",
    "experiment_dir",
]

_NUMERIC_LEADERBOARD_COLUMNS = {
    "split_seed",
    "n_test",
    "n_train_matches",
    "n_train_rows",
    "n_val_matches",
    "n_test_matches",
    "n_stability_players",
    *ALL_METRICS,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _as_float_series(values: Any, index: pd.Index, name: str) -> pd.Series:
    """Convert arrays/lists/Series to a float Series aligned positionally."""
    if isinstance(values, pd.Series):
        array = pd.to_numeric(values.to_numpy(), errors="coerce").astype(float)
    else:
        array = np.asarray(values, dtype=float).ravel()
    if len(array) != len(index):
        raise ValueError(
            f"'{name}' length ({len(array)}) does not match DataFrame rows ({len(index)})"
        )
    return pd.Series(array, index=index, name=name, dtype="float64")


def _resolve_column(
    df: pd.DataFrame,
    explicit: str | None,
    candidates: Sequence[str] = (),
) -> str | None:
    if explicit is not None:
        return explicit if explicit in df.columns else None
    return next((c for c in candidates if c in df.columns), None)


def _coerce_bool_series(series: pd.Series) -> pd.Series:
    """Coerce bool / 0-1 / 'true'/'false' values to a boolean Series."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    non_null = series.dropna()
    if len(non_null) and non_null.map(
        lambda v: isinstance(v, (bool, np.bool_))
    ).all():
        return series.map({True: True, False: False}).fillna(False).astype(bool)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().any():
        return numeric.fillna(0).ne(0)
    text = series.astype("string").str.strip().str.lower()
    return text.isin(["true", "1", "yes", "y", "t"]).fillna(False).astype(bool)


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = stats.pearsonr(x, y).statistic
    return _to_float_or_none(value)


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        value = stats.spearmanr(x, y).statistic
    return _to_float_or_none(value)


# ---------------------------------------------------------------------------
# Metric groups
# ---------------------------------------------------------------------------


def compute_win_metrics(
    y_true: Any,
    y_prob: Any,
) -> dict[str, float | None]:
    """Win prediction and calibration metrics (AUC, log-loss, Brier)."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    if len(y) != len(p):
        raise ValueError("y_true and y_prob must have the same length")
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    result: dict[str, float | None] = {k: None for k in WIN_METRICS}
    if len(y) == 0:
        return result
    y_bin = (y > 0.5).astype(int)
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    if len(np.unique(y_bin)) == 2:
        result["win_roc_auc"] = _to_float_or_none(roc_auc_score(y_bin, p_clip))
    result["win_logloss"] = _to_float_or_none(
        -np.mean(y_bin * np.log(p_clip) + (1 - y_bin) * np.log(1.0 - p_clip))
    )
    result["win_brier"] = _to_float_or_none(np.mean((p_clip - y_bin) ** 2))
    return result


def _adjacent_tier_aucs(
    int_ranks: np.ndarray,
    score_array: np.ndarray,
) -> dict[str, float]:
    """Pairwise adjacent-tier AUCs (tier k vs tier k+1) on aligned arrays."""
    pairs: dict[str, float] = {}
    for tier in range(1, 10):
        low_mask = int_ranks == tier
        high_mask = int_ranks == tier + 1
        if not low_mask.any() or not high_mask.any():
            continue
        y_pair = np.concatenate(
            [np.zeros(low_mask.sum(), dtype=int), np.ones(high_mask.sum(), dtype=int)]
        )
        s_pair = np.concatenate([score_array[low_mask], score_array[high_mask]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auc = _to_float_or_none(roc_auc_score(y_pair, s_pair))
        if auc is not None:
            pairs[f"{tier}v{tier + 1}"] = auc
    return pairs


def compute_rank_metrics(
    df: pd.DataFrame,
    scores: pd.Series,
    *,
    rank_col: str | None = None,
    player_col: str | None = "player_id",
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Rank discrimination: mean-score vs rank Spearman + adjacent-tier AUC.

    Rows without a valid rank (e.g. NaN in ``tier_numeric``) are dropped.  If a
    role/position column is present with at least two roles, both metrics are
    computed within role and macro-averaged, so systematic role offsets (e.g.
    Support vs Mid score scales) do not masquerade as rank discrimination.
    """
    result: dict[str, float | None] = {k: None for k in RANK_METRICS}
    details: dict[str, Any] = {
        "rank_level": None,
        "n_rank_rows": 0,
        "n_rank_players": 0,
        "adjacent_tier_pairs": {},
        "tier_counts": {},
        "role_stratified": False,
        "roles_used": [],
    }
    try:
        ranks = resolve_player_rank(df, rank_col)
    except (KeyError, ValueError) as exc:
        details["rank_reason"] = str(exc)
        return result, details
    ranks = pd.Series(np.asarray(ranks, dtype=float), index=df.index)
    score_values = pd.Series(np.asarray(scores, dtype=float), index=df.index)
    valid = score_values.notna() & ranks.notna()
    n_valid = int(valid.sum())
    details["n_rank_rows"] = n_valid
    if n_valid < 3:
        details["rank_reason"] = "not_enough_rank_rows"
        return result, details

    valid_scores = score_values[valid]
    valid_ranks = ranks[valid]
    details["tier_counts"] = {
        RANK_LABELS.get(int(k), str(k)): int(v)
        for k, v in valid_ranks.round().astype(int).value_counts().sort_index().items()
    }

    # Optional role grouping to avoid mixing role score scales.
    role_name = _resolve_column(df, None, ("position", "role", "team_position"))
    role_values: pd.Series | None = None
    if role_name is not None:
        candidate_roles = (
            df.loc[valid, role_name]
            .astype("string")
            .str.strip()
            .str.upper()
            .fillna("__missing__")
        )
        if candidate_roles.nunique() >= 2:
            role_values = candidate_roles

    # Rank Spearman: mean score per player vs the player's rank.
    player_name = player_col if player_col and player_col in df.columns else None
    computed_player_level = False
    if player_name is not None:
        work = pd.DataFrame(
            {
                "player": df.loc[valid, player_name].to_numpy(),
                "score": valid_scores.to_numpy(),
                "rank": valid_ranks.to_numpy(),
            }
        )
        if role_values is not None:
            work["role"] = role_values.to_numpy()
        work = work[work["player"].notna()]
        if not work.empty:
            if role_values is not None:
                per_player_role = work.groupby(["player", "role"], sort=False).agg(
                    mean_score=("score", "mean"),
                    rank=("rank", "median"),
                    n_games=("score", "size"),
                )
                per_player = work.groupby("player", sort=False).agg(
                    mean_score=("score", "mean"),
                    rank=("rank", "median"),
                    n_games=("score", "size"),
                )
                details["n_rank_players"] = int(len(per_player))
                role_corrs: dict[str, float] = {}
                for role_value, group in per_player_role.groupby(level="role", sort=False):
                    if len(group) < 3:
                        continue
                    value = _spearman(
                        group["mean_score"].to_numpy(), group["rank"].to_numpy()
                    )
                    if value is not None:
                        role_corrs[str(role_value)] = value
                if len(role_corrs) >= 2:
                    result["rank_spearman"] = _to_float_or_none(
                        float(np.mean(list(role_corrs.values())))
                    )
                    details["rank_level"] = "player_role"
                    details["role_stratified"] = True
                    details["roles_used"] = list(role_corrs)
                    details["rank_spearman_by_role"] = role_corrs
                    computed_player_level = True
                elif len(per_player) >= 3:
                    value = _spearman(
                        per_player["mean_score"].to_numpy(), per_player["rank"].to_numpy()
                    )
                    if value is not None:
                        result["rank_spearman"] = value
                        details["rank_level"] = "player"
                        computed_player_level = True
            else:
                per_player = work.groupby("player", sort=False).agg(
                    mean_score=("score", "mean"),
                    rank=("rank", "median"),
                    n_games=("score", "size"),
                )
                details["n_rank_players"] = int(len(per_player))
                if len(per_player) >= 3:
                    value = _spearman(
                        per_player["mean_score"].to_numpy(), per_player["rank"].to_numpy()
                    )
                    if value is not None:
                        result["rank_spearman"] = value
                        details["rank_level"] = "player"
                        computed_player_level = True
    if not computed_player_level:
        if role_values is not None:
            role_corrs = {}
            work_rows = pd.DataFrame(
                {
                    "role": role_values.to_numpy(),
                    "score": valid_scores.to_numpy(),
                    "rank": valid_ranks.to_numpy(),
                }
            )
            for role_value, group in work_rows.groupby("role", sort=False):
                if len(group) < 3:
                    continue
                value = _spearman(group["score"].to_numpy(), group["rank"].to_numpy())
                if value is not None:
                    role_corrs[str(role_value)] = value
            if len(role_corrs) >= 2:
                result["rank_spearman"] = _to_float_or_none(
                    float(np.mean(list(role_corrs.values())))
                )
                details["rank_level"] = "row_role"
                details["role_stratified"] = True
                details["roles_used"] = list(role_corrs)
                details["rank_spearman_by_role"] = role_corrs
                computed_player_level = True
        if not computed_player_level:
            value = _spearman(valid_scores.to_numpy(), valid_ranks.to_numpy())
            if value is not None:
                result["rank_spearman"] = value
                details["rank_level"] = "row"

    # Adjacent tier AUC: average pairwise AUC for (tier k vs tier k+1).
    int_ranks = valid_ranks.round().astype(int).to_numpy()
    score_array = valid_scores.to_numpy()
    pairs: dict[str, float] = {}
    role_stratified_auc = False
    if role_values is not None:
        per_role_pairs: dict[str, dict[str, float]] = {}
        for role_value in pd.unique(role_values.to_numpy()):
            mask = role_values.to_numpy() == role_value
            role_pairs = _adjacent_tier_aucs(int_ranks[mask], score_array[mask])
            if role_pairs:
                per_role_pairs[str(role_value)] = role_pairs
        if len(per_role_pairs) >= 2:
            all_pairs = sorted({k for p in per_role_pairs.values() for k in p})
            for pair_key in all_pairs:
                values = [p[pair_key] for p in per_role_pairs.values() if pair_key in p]
                if values:
                    pairs[pair_key] = float(np.mean(values))
            if pairs:
                role_stratified_auc = True
                details["roles_used"] = sorted(
                    set(details.get("roles_used", [])) | set(per_role_pairs)
                )
    if not role_stratified_auc:
        pairs = _adjacent_tier_aucs(int_ranks, score_array)
    details["adjacent_tier_pairs"] = pairs
    if role_stratified_auc:
        details["role_stratified"] = True
    if pairs:
        result["adjacent_tier_auc"] = _to_float_or_none(float(np.mean(list(pairs.values()))))
    return result, details


def compute_split_half_metrics(
    stability_split: StabilityEvalSplit | None,
    stability_scores: pd.Series,
    *,
    min_players: int = 10,
) -> tuple[dict[str, float | None], pd.DataFrame, dict[str, Any]]:
    """Split-Half stability: per-player mean score on even vs odd games.

    Fewer than ``min_players`` (default 10) players with both halves available
    -> metrics stay ``None`` with an explanatory ``details['reason']``.
    """
    result: dict[str, float | None] = {k: None for k in STABILITY_METRICS}
    empty = pd.DataFrame(columns=["player_id", "even_score", "odd_score"])
    details: dict[str, Any] = {"n_players": 0, "n_rows": 0}
    if stability_split is None or stability_split.rows.empty:
        details["reason"] = "no_stability_rows"
        return result, empty, details
    rows = stability_split.rows
    if not stability_scores.index.is_unique:
        raise ValueError("Stability score Series must have a unique index")
    row_indices = rows["row_index"].to_numpy()
    present_mask = rows["row_index"].isin(stability_scores.index).to_numpy()
    missing_index = int((~present_mask).sum())
    details["n_rows_expected"] = int(len(rows))
    details["n_rows_missing_index"] = missing_index
    if missing_index > 0:
        warnings.warn(
            f"Stability scores are missing {missing_index} of {len(rows)} cohort row indices; "
            "pass full out-of-fold stability scores aligned to the full dataset.",
            stacklevel=2,
        )
    aligned = stability_scores.reindex(row_indices).to_numpy(dtype=float)
    work = pd.DataFrame(
        {
            "player_id": rows["player_id"].to_numpy(),
            "parity": rows["parity"].to_numpy(),
            "score": aligned,
        }
    ).dropna(subset=["score"])
    details["n_rows"] = int(len(work))
    details["score_coverage"] = (
        float(len(work) / len(rows)) if len(rows) else 0.0
    )
    if work.empty or work["player_id"].nunique() < 2:
        details["reason"] = "no_scores_for_stability_rows"
        return result, empty, details
    means = (
        work.groupby(["player_id", "parity"], sort=False)["score"]
        .mean()
        .unstack("parity")
    )
    for column in ("even", "odd"):
        if column not in means.columns:
            means[column] = np.nan
    means = means[["even", "odd"]].dropna()
    details["n_players"] = int(len(means))
    out = means.reset_index().rename(columns={"even": "even_score", "odd": "odd_score"})
    out = out[["player_id", "even_score", "odd_score"]].reset_index(drop=True)
    min_required = max(3, int(min_players))
    if len(means) < min_required:
        if len(means) < 3:
            details["reason"] = "fewer_than_3_players_with_both_halves"
        else:
            details["reason"] = f"fewer_than_{min_required}_stability_players"
        return result, out, details
    even_values = means["even"].to_numpy(dtype=float)
    odd_values = means["odd"].to_numpy(dtype=float)
    result["split_half_r"] = _pearson(even_values, odd_values)
    result["split_half_spearman"] = _spearman(even_values, odd_values)
    if result["split_half_r"] is None:
        details["reason"] = "constant_half_scores"
    return result, out, details


def compute_stability_diagnostics(
    stability_split: StabilityEvalSplit | None,
    stability_scores: pd.Series | None,
    df: pd.DataFrame | None,
    *,
    win_col: str | None = None,
    position_col: str | None = None,
    min_games_for_auc: int = 10,
    min_wins_for_auc: int = 3,
    min_losses_for_auc: int = 3,
    on_role_min_matches: int = 16,
    on_role_min_players: int = 3,
) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Within-player sensitivity and main-role stability diagnostics.

    Computed strictly on the stability cohort rows:

    * ``within_player_win_auc`` -- mean/median per-player ROC-AUC separating
      the player's own wins from own losses (players with >= ``min_games_for_auc``
      games and >= ``min_wins_for_auc`` wins / >= ``min_losses_for_auc`` losses).
      ``within_player_on_role_win_auc`` repeats this on the player's dominant
      role only.
    * ``within_player_score_std`` -- mean/median per-player score std, compared
      with the overall std across the stability cohort.
    * autofill statistics -- dominant role = mode of ``position`` per player;
      ``autofill_rate_pct`` = share of off-role rows; ``autofill_score_delta`` =
      mean per-player (mean off-role score - mean main-role score).
    * ``on_role_split_half_r`` / ``on_role_split_half_spearman`` -- chronological
      even/odd split-half on main-role games only (new parity sequence within
      main-role games) for players with >= ``on_role_min_matches`` main-role
      games.
    """
    result: dict[str, float | None] = {
        key: None for key in STABILITY_DIAGNOSTIC_METRICS
    }
    details: dict[str, Any] = {
        "reason": None,
        "alignment": None,
        "n_rows": 0,
        "n_players": 0,
        "n_players_for_within_auc": 0,
        "n_on_role_players": 0,
        "params": {
            "min_games_for_auc": int(min_games_for_auc),
            "min_wins_for_auc": int(min_wins_for_auc),
            "min_losses_for_auc": int(min_losses_for_auc),
            "on_role_min_matches": int(on_role_min_matches),
            "on_role_min_players": int(on_role_min_players),
        },
        "metrics": {key: None for key in STABILITY_DIAGNOSTIC_METRICS},
        "within_player_win_auc": {
            "mean": None,
            "median": None,
            "n_players": 0,
            "n_players_for_within_auc": 0,
            "on_role_mean": None,
            "on_role_median": None,
            "on_role_n_players": 0,
            "reason": None,
        },
        "within_player_score_std": {
            "mean": None,
            "median": None,
            "overall_std": None,
            "ratio_mean_to_overall": None,
            "n_players": 0,
            "reason": None,
        },
        "autofill": {
            "dominant_role_counts": {},
            "autofill_rate_pct": None,
            "autofill_score_delta": None,
            "autofill_score_delta_median": None,
            "n_players_with_both": 0,
            "n_rows_on_role": 0,
            "n_rows_off_role": 0,
            "reason": None,
        },
        "on_role_split_half": {
            "r": None,
            "spearman": None,
            "n_players": 0,
            "n_on_role_players": 0,
            "n_rows_on_role": 0,
            "min_matches": int(on_role_min_matches),
            "reason": None,
        },
    }
    if stability_split is None or stability_split.rows.empty:
        details["reason"] = "no_stability_rows"
        return result, details
    if stability_scores is None or df is None:
        details["reason"] = "missing_scores_or_frame"
        return result, details
    rows = stability_split.rows
    if "player_id" not in rows.columns or "row_index" not in rows.columns:
        details["reason"] = "missing_stability_columns"
        return result, details

    row_index = rows["row_index"].to_numpy()
    labels_present = bool(
        row_index.size and pd.Index(row_index).isin(df.index).all()
    )
    row_pos_valid = False
    row_pos = np.array([], dtype=int)
    if "row_pos" in rows.columns:
        candidate_pos = rows["row_pos"].to_numpy(dtype=int)
        if (
            candidate_pos.size == len(rows)
            and (candidate_pos >= 0).all()
            and (candidate_pos < len(df)).all()
        ):
            row_pos = candidate_pos
            row_pos_valid = True

    def _align_series(values: Any, name: str) -> tuple[np.ndarray, str]:
        if isinstance(values, pd.Series):
            s = pd.to_numeric(values, errors="coerce")
            if row_index.size and pd.Index(row_index).isin(s.index).all():
                return (
                    s.reindex(row_index).to_numpy(dtype=float),
                    "row_index_labels",
                )
            if len(s) == len(rows) and len(s) != len(df):
                return s.to_numpy(dtype=float), "row_order"
            if len(s) == len(df):
                arr = s.to_numpy(dtype=float)
                if labels_present and np.issubdtype(row_index.dtype, np.integer):
                    ints = row_index.astype(int)
                    if ints.size and ints.min() >= 0 and ints.max() < len(df):
                        return arr[ints], "row_index_positions"
                if row_pos_valid:
                    return arr[row_pos], "row_pos"
            if len(s) == len(rows):
                return s.to_numpy(dtype=float), "row_order"
            return (
                pd.Series(s, dtype=float).reindex(row_index).to_numpy(dtype=float),
                "row_index_labels",
            )
        arr = np.asarray(values, dtype=float).ravel()
        if len(arr) == len(rows):
            return arr, "row_order"
        if len(arr) == len(df):
            if labels_present and np.issubdtype(row_index.dtype, np.integer):
                ints = row_index.astype(int)
                if ints.size and ints.min() >= 0 and ints.max() < len(df):
                    return arr[ints], "row_index_positions"
            if row_pos_valid:
                return arr[row_pos], "row_pos"
        return np.full(len(rows), np.nan, dtype=float), "none"

    def _align_column(column: str | None) -> tuple[pd.Series | None, str]:
        if column is None or column not in df.columns:
            return None, "missing"
        if labels_present:
            return (
                df[column].reindex(row_index).reset_index(drop=True),
                "row_index_labels",
            )
        if row_pos_valid:
            return (
                pd.Series(
                    df[column].to_numpy()[row_pos], index=np.arange(len(rows))
                ),
                "row_pos",
            )
        if np.issubdtype(row_index.dtype, np.integer):
            ints = row_index.astype(int)
            if ints.size and ints.min() >= 0 and ints.max() < len(df):
                return (
                    pd.Series(
                        df[column].to_numpy()[ints], index=np.arange(len(rows))
                    ),
                    "row_index_positions",
                )
        return None, "none"

    score_array, score_align = _align_series(stability_scores, "score")
    details["alignment"] = score_align

    resolved_win = win_col
    if resolved_win is None or resolved_win not in df.columns:
        resolved_win = next(
            (
                c
                for c in ("win", "is_win", "victory", "game_result", "result")
                if c in df.columns
            ),
            None,
        )
    resolved_position = position_col
    if resolved_position is None or resolved_position not in df.columns:
        resolved_position = next(
            (c for c in ("position", "role", "team_position") if c in df.columns),
            None,
        )

    work = pd.DataFrame(
        {
            "player": rows["player_id"].to_numpy(),
            "score": score_array,
        }
    )
    work["_row_order"] = np.arange(len(work), dtype=int)
    if "game_order" in rows.columns:
        work["game_order"] = pd.to_numeric(
            rows["game_order"], errors="coerce"
        ).to_numpy()
    else:
        work["game_order"] = work["_row_order"].to_numpy()

    win_series, _ = _align_column(resolved_win)
    if win_series is not None:
        if pd.api.types.is_bool_dtype(win_series):
            win_numeric = win_series.astype(float)
        else:
            win_numeric = pd.to_numeric(win_series, errors="coerce").astype(float)
        work["win"] = win_numeric.to_numpy(dtype=float)
    else:
        work["win"] = np.nan

    pos_series, _ = _align_column(resolved_position)
    if pos_series is not None:
        pos_text = (
            pos_series.astype("string").str.strip().str.upper()
        )
        pos_text = pos_text.where(
            pos_text.notna() & ~pos_text.isin(["", "<NA>", "NAN", "NONE"]), pd.NA
        )
        work["position"] = pos_text.to_numpy(dtype=object)
    else:
        work["position"] = pd.NA

    work = work[
        work["player"].notna()
        & np.isfinite(work["score"].to_numpy(dtype=float))
    ].copy()
    details["n_rows"] = int(len(work))
    details["n_players"] = int(work["player"].nunique()) if len(work) else 0
    if work.empty:
        details["reason"] = "no_valid_stability_rows"
        return result, details

    # --- Within-player score std vs overall std --------------------------
    std_info = details["within_player_score_std"]
    std_counts = work.groupby("player", sort=False)["score"].count()
    multi_players = std_counts[std_counts >= 2].index
    if len(multi_players) > 0:
        per_player_std = (
            work.loc[work["player"].isin(multi_players)]
            .groupby("player", sort=False)["score"]
            .std(ddof=0)
            .dropna()
        )
        overall_std = float(np.std(work["score"].to_numpy(dtype=float), ddof=0))
        if len(per_player_std) > 0:
            mean_std = float(per_player_std.mean())
            std_info["mean"] = _to_float_or_none(mean_std)
            std_info["median"] = _to_float_or_none(
                float(per_player_std.median())
            )
            std_info["overall_std"] = _to_float_or_none(overall_std)
            std_info["ratio_mean_to_overall"] = _to_float_or_none(
                mean_std / overall_std if overall_std > 1e-12 else None
            )
            std_info["n_players"] = int(len(per_player_std))
            result["within_player_score_std"] = _to_float_or_none(mean_std)
        else:
            std_info["reason"] = "no_players_with_2_scores"
    else:
        std_info["reason"] = "no_players_with_2_scores"

    # --- Dominant role / autofill statistics ------------------------------
    autofill_info = details["autofill"]
    has_position = work["position"].notna().to_numpy()
    dominant_roles: dict[Any, str] = {}
    if has_position.any():
        pos_work = work.loc[has_position]
        modes = (
            pos_work.groupby("player", sort=False)["position"]
            .agg(lambda values: str(values.mode().iloc[0]) if not values.mode().empty else None)
        )
        dominant_roles = {
            player: role for player, role in modes.items() if role is not None
        }
        autofill_info["dominant_role_counts"] = {
            str(role): int(count)
            for role, count in pd.Series(list(dominant_roles.values()))
            .value_counts()
            .sort_index()
            .items()
        }
    else:
        autofill_info["reason"] = "missing_position_column"
    work["dominant_role"] = work["player"].map(dominant_roles)
    has_dom = (
        work["dominant_role"].notna() & work["position"].notna()
    )
    is_autofill = has_dom & (
        work["position"].astype(str) != work["dominant_role"].astype(str)
    )
    n_valid_pos = int(has_dom.sum())
    n_off_role = int(is_autofill.sum())
    n_on_role = n_valid_pos - n_off_role
    autofill_info["n_rows_on_role"] = n_on_role
    autofill_info["n_rows_off_role"] = n_off_role
    if n_valid_pos > 0:
        rate = float(n_off_role / n_valid_pos * 100.0)
        autofill_info["autofill_rate_pct"] = _to_float_or_none(rate)
        result["autofill_rate_pct"] = _to_float_or_none(rate)
    elif autofill_info["reason"] is None:
        autofill_info["reason"] = "no_valid_position_rows"

    deltas: list[float] = []
    if has_dom.any():
        for _, group in work.loc[has_dom].groupby("player", sort=False):
            off = group.loc[
                group["position"].astype(str)
                != group["dominant_role"].astype(str),
                "score",
            ]
            main = group.loc[
                group["position"].astype(str)
                == group["dominant_role"].astype(str),
                "score",
            ]
            if len(off) > 0 and len(main) > 0:
                deltas.append(float(off.mean() - main.mean()))
    autofill_info["n_players_with_both"] = int(len(deltas))
    if deltas:
        delta_array = np.asarray(deltas, dtype=float)
        autofill_info["autofill_score_delta"] = _to_float_or_none(
            float(np.mean(delta_array))
        )
        autofill_info["autofill_score_delta_median"] = _to_float_or_none(
            float(np.median(delta_array))
        )
        result["autofill_score_delta"] = _to_float_or_none(
            float(np.mean(delta_array))
        )
    else:
        if autofill_info["reason"] is None:
            autofill_info["reason"] = "no_players_with_both_autofill_and_main_role"

    # --- On-role chronological split-half ---------------------------------
    on_role_info = details["on_role_split_half"]
    if dominant_roles:
        on_role_rows = work.loc[has_dom & (~is_autofill)].copy()
        on_role_rows = on_role_rows.sort_values(
            ["player", "game_order", "_row_order"], kind="mergesort"
        )
        counts = on_role_rows.groupby("player", sort=False).size()
        eligible_on_role = counts[counts >= int(on_role_min_matches)].index
        on_role_rows = on_role_rows[
            on_role_rows["player"].isin(eligible_on_role)
        ].copy()
        on_role_info["n_rows_on_role"] = int(len(on_role_rows))
        if not on_role_rows.empty:
            on_role_rows["_seq"] = (
                on_role_rows.groupby("player", sort=False).cumcount().astype(int)
            )
            on_role_rows["parity"] = np.where(
                on_role_rows["_seq"].to_numpy() % 2 == 0, "even", "odd"
            )
            means = (
                on_role_rows.groupby(["player", "parity"], sort=False)["score"]
                .mean()
                .unstack("parity")
            )
            for col in ("even", "odd"):
                if col not in means.columns:
                    means[col] = np.nan
            means = means[["even", "odd"]].dropna()
            n_on_role_players = int(len(means))
            on_role_info["n_players"] = n_on_role_players
            on_role_info["n_on_role_players"] = n_on_role_players
            details["n_on_role_players"] = n_on_role_players
            if n_on_role_players >= max(3, int(on_role_min_players)):
                even_values = means["even"].to_numpy(dtype=float)
                odd_values = means["odd"].to_numpy(dtype=float)
                r_value = _pearson(even_values, odd_values)
                rho_value = _spearman(even_values, odd_values)
                on_role_info["r"] = r_value
                on_role_info["spearman"] = rho_value
                result["on_role_split_half_r"] = r_value
                result["on_role_split_half_spearman"] = rho_value
                if r_value is None:
                    on_role_info["reason"] = "constant_half_scores"
            else:
                on_role_info["reason"] = (
                    f"fewer_than_{max(3, int(on_role_min_players))}_on_role_players"
                )
        else:
            on_role_info["reason"] = "no_players_with_enough_main_role_games"
    else:
        on_role_info["reason"] = "missing_position_column"

    # --- Within-player win AUC (all games and main-role only) -------------
    auc_info = details["within_player_win_auc"]
    if resolved_win is None or not np.isfinite(work["win"].to_numpy(dtype=float)).any():
        auc_info["reason"] = "missing_win_column"
    else:
        work_with_win = work.loc[work["win"].notna()].copy()
        all_aucs: list[float] = []
        role_aucs: list[float] = []
        for player, group in work_with_win.groupby("player", sort=False):
            y = (group["win"].to_numpy(dtype=float) > 0.5).astype(int)
            s = group["score"].to_numpy(dtype=float)
            if (
                len(y) >= int(min_games_for_auc)
                and int(y.sum()) >= int(min_wins_for_auc)
                and int(len(y) - y.sum()) >= int(min_losses_for_auc)
            ):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        auc = float(roc_auc_score(y, s))
                    if np.isfinite(auc):
                        all_aucs.append(auc)
                except ValueError:
                    pass
                if player in dominant_roles:
                    role_mask = (
                        group["position"].astype(str).to_numpy()
                        == str(dominant_roles[player])
                    )
                    y_role = y[role_mask]
                    s_role = s[role_mask]
                    if (
                        len(y_role) >= int(min_games_for_auc)
                        and int(y_role.sum()) >= int(min_wins_for_auc)
                        and int(len(y_role) - y_role.sum())
                        >= int(min_losses_for_auc)
                    ):
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                auc_role = float(roc_auc_score(y_role, s_role))
                            if np.isfinite(auc_role):
                                role_aucs.append(auc_role)
                        except ValueError:
                            pass
        if all_aucs:
            arr = np.asarray(all_aucs, dtype=float)
            auc_info["mean"] = _to_float_or_none(float(np.mean(arr)))
            auc_info["median"] = _to_float_or_none(float(np.median(arr)))
            auc_info["n_players"] = int(len(arr))
            auc_info["n_players_for_within_auc"] = int(len(arr))
            details["n_players_for_within_auc"] = int(len(arr))
            result["within_player_win_auc"] = _to_float_or_none(float(np.mean(arr)))
        else:
            auc_info["reason"] = "no_eligible_players_for_within_auc"
        if role_aucs:
            role_arr = np.asarray(role_aucs, dtype=float)
            auc_info["on_role_mean"] = _to_float_or_none(float(np.mean(role_arr)))
            auc_info["on_role_median"] = _to_float_or_none(float(np.median(role_arr)))
            auc_info["on_role_n_players"] = int(len(role_arr))
            result["within_player_on_role_win_auc"] = _to_float_or_none(
                float(np.mean(role_arr))
            )
        elif dominant_roles:
            auc_info["on_role_reason"] = "no_eligible_players_for_on_role_within_auc"
        else:
            auc_info["on_role_reason"] = "missing_position_column"

    details["metrics"] = {
        key: _to_float_or_none(result.get(key))
        for key in STABILITY_DIAGNOSTIC_METRICS
    }
    return result, details


def compute_teammate_corr(
    df: pd.DataFrame,
    scores: pd.Series,
    *,
    match_col: str | None = "match_id",
    team_col: str | None = "team_id",
    n_teammates: int = 4,
    seed: int = 42,
) -> tuple[float | None, dict[str, Any]]:
    """Correlation of own score with mean score of OTHER teammates (excludes self).

    For a 5-player team with ``n_teammates=4`` this is the mean of the other
    four allies in the same match/team; the player's own score is never part of
    the teammate average (which would create artificial autocorrelation).
    """
    details: dict[str, Any] = {"n_pairs": 0, "n_teammates": int(n_teammates)}
    match_name = _resolve_column(df, match_col, ("match_id", "game_id", "match"))
    team_name = _resolve_column(df, team_col, ("team_id", "team", "team_side", "side"))
    if match_name is None or team_name is None:
        details["reason"] = "missing_match_or_team_column"
        return None, details
    if isinstance(scores, pd.Series):
        if df.index.isin(scores.index).all():
            score_array = pd.to_numeric(
                scores.reindex(df.index), errors="coerce"
            ).to_numpy(dtype=float)
        else:
            score_array = pd.to_numeric(scores, errors="coerce").to_numpy(dtype=float)
    else:
        score_array = np.asarray(scores, dtype=float).ravel()
    if len(score_array) != len(df):
        raise ValueError(
            f"'scores' length ({len(score_array)}) does not match DataFrame rows ({len(df)})"
        )
    work = pd.DataFrame(
        {
            "match": df[match_name].to_numpy(),
            "team": df[team_name].to_numpy(),
            "score": score_array,
        }
    )
    work = work[
        work["match"].notna()
        & work["team"].notna()
        & np.isfinite(work["score"].to_numpy(dtype=float))
    ]
    if work.empty:
        details["reason"] = "no_valid_rows"
        return None, details
    rng = np.random.default_rng(int(seed))
    own: list[float] = []
    mates: list[float] = []
    for _, group in work.groupby(["match", "team"], sort=False):
        values = group["score"].to_numpy(dtype=float)
        m = len(values)
        if m < 2:
            continue
        for pos in range(m):
            pool = [j for j in range(m) if j != pos]
            if len(pool) > n_teammates:
                selected = rng.choice(pool, size=n_teammates, replace=False)
                mate_mean = float(np.mean(values[selected]))
            else:
                mate_mean = float(np.mean(values[pool]))
            own.append(float(values[pos]))
            mates.append(mate_mean)
    details["n_pairs"] = int(len(own))
    if len(own) < 3:
        details["reason"] = "fewer_than_3_pairs"
        return None, details
    corr = _pearson(np.asarray(own), np.asarray(mates))
    if corr is None:
        details["reason"] = "constant_scores"
    return corr, details


def _tier_values(df: pd.DataFrame, tier_col: str | None = None) -> tuple[pd.Series | None, str | None]:
    column = _resolve_column(
        df,
        tier_col,
        ("tier_label", "tier", "tier_numeric", "player_rank"),
    )
    if column is None:
        return None, None
    series = df[column]
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        values = pd.to_numeric(series, errors="coerce").round().astype("string")
    else:
        values = series.astype("string").str.strip().str.upper()
    values = values.where(values.notna() & ~values.isin(["", "<NA>"]), pd.NA)
    return values, column


def compute_within_tier_teammate_corr(
    df: pd.DataFrame,
    scores: pd.Series,
    *,
    tier_col: str | None = None,
    match_col: str | None = "match_id",
    team_col: str | None = "team_id",
    n_teammates: int = 4,
    seed: int = 42,
) -> tuple[float | None, dict[str, Any]]:
    """Teammate correlation after removing the match/player tier main effect.

    All 10 players of a match usually share one ``tier_label``.  Raw
    ``teammate_corr`` therefore mixes true team dependence with the common
    tier level.  Here each player's score is demeaned by the mean score of its
    tier group (computed on ``df``, i.e. the eval/test frame), then the same
    leave-self-out teammate correlation is computed on those within-tier
    residuals.  Raw ``teammate_corr`` is preserved separately.
    """
    details: dict[str, Any] = {
        "n_pairs": 0,
        "n_teammates": int(n_teammates),
        "n_tiers": 0,
        "method": "demean_score_by_tier_then_teammate_corr",
    }
    tiers, resolved_col = _tier_values(df, tier_col)
    details["tier_col"] = resolved_col
    if tiers is None:
        details["reason"] = "missing_tier_column"
        return None, details
    if isinstance(scores, pd.Series):
        if df.index.isin(scores.index).all():
            score_array = pd.to_numeric(
                scores.reindex(df.index), errors="coerce"
            ).to_numpy(dtype=float)
        else:
            score_array = pd.to_numeric(scores, errors="coerce").to_numpy(dtype=float)
    else:
        score_array = np.asarray(scores, dtype=float).ravel()
    if len(score_array) != len(df):
        raise ValueError(
            f"'scores' length ({len(score_array)}) does not match DataFrame rows ({len(df)})"
        )
    work = pd.DataFrame(
        {"tier": tiers.to_numpy(), "score": score_array}, index=df.index
    )
    valid = work["tier"].notna() & np.isfinite(work["score"].to_numpy(dtype=float))
    work = work.loc[valid]
    if work.empty:
        details["reason"] = "no_valid_rows"
        return None, details
    tier_counts = work.groupby("tier", sort=False)["score"].size()
    eligible_tiers = tier_counts[tier_counts >= 2].index
    work = work.loc[work["tier"].isin(eligible_tiers)].copy()
    details["n_tiers"] = int(work["tier"].nunique())
    if work.empty or work["tier"].nunique() < 1:
        details["reason"] = "not_enough_tiers"
        return None, details
    tier_mean = work.groupby("tier", sort=False)["score"].transform("mean")
    demeaned = pd.Series(np.nan, index=df.index, dtype="float64")
    demeaned.loc[work.index] = (
        work["score"].to_numpy(dtype=float) - tier_mean.to_numpy(dtype=float)
    )
    corr, inner = compute_teammate_corr(
        df,
        demeaned,
        match_col=match_col,
        team_col=team_col,
        n_teammates=n_teammates,
        seed=seed,
    )
    details.update(inner)
    details["n_tiers"] = int(work["tier"].nunique())
    details["tier_col"] = resolved_col
    details["method"] = "demean_score_by_tier_then_teammate_corr"
    return corr, details


def compute_player_rank_spearman(
    stability_split: StabilityEvalSplit | None,
    stability_scores: pd.Series | None,
    df: pd.DataFrame | None,
    *,
    rank_col: str | None = None,
    player_col: str = "player_id",
) -> tuple[float | None, dict[str, Any]]:
    """Spearman(player's mean stability-cohort score, player's rank).

    Uses the stability sample where every retained player has >= min_matches
    games; averages the player's score across all their stability games and
    correlates it with the player's numeric tier (1..10).  Returned in
    ``details`` (not a leaderboard column) as a long-run rank-quality check.

    Also reports ``by_role`` (Spearman within each dominant player role) and
    ``role_adjusted`` (Spearman after subtracting the role mean from both the
    player's mean score and the player's rank), so role-level score offsets do
    not masquerade as rank discrimination.
    """
    details: dict[str, Any] = {
        "n_players": 0,
        "n_rows": 0,
        "rank_col": None,
        "reason": None,
        "rank_alignment": None,
        "role_col": None,
        "by_role": {},
        "by_role_n_players": {},
        "role_adjusted": None,
        "role_stratified_mean": None,
    }
    if stability_split is None or stability_split.rows.empty:
        details["reason"] = "no_stability_rows"
        return None, details
    if stability_scores is None or df is None:
        details["reason"] = "missing_scores_or_frame"
        return None, details
    rows = stability_split.rows
    if "player_id" not in rows.columns or "row_index" not in rows.columns:
        details["reason"] = "missing_stability_columns"
        return None, details

    try:
        ranks = resolve_player_rank(df, rank_col)
        resolved_rank_col = rank_col or next(
            (c for c in ("player_rank", "tier_numeric", "tier_label", "tier") if c in df.columns),
            None,
        )
        details["rank_col"] = resolved_rank_col
    except (KeyError, ValueError) as exc:
        details["reason"] = f"rank_unavailable: {exc}"
        return None, details
    ranks = pd.Series(np.asarray(ranks, dtype=float), index=df.index)

    row_index = rows["row_index"].to_numpy()
    # Label alignment is the primary contract: row_index are labels in ``df``.
    # The old check ``df.index.isin(row_index).all()`` asked the wrong question
    # (whether ALL frame labels were in the cohort) and silently fell back to
    # ``row_pos`` for subset stability cohorts, mixing unrelated rows' ranks.
    labels_present = bool(
        row_index.size and pd.Index(row_index).isin(df.index).all()
    )
    if isinstance(stability_scores, pd.Series):
        s = stability_scores
        if row_index.size and pd.Index(row_index).isin(s.index).all():
            score_aligned = pd.to_numeric(
                s.reindex(row_index), errors="coerce"
            ).to_numpy(dtype=float)
        elif len(s) == len(df):
            score_aligned = pd.to_numeric(
                s.iloc[row_index], errors="coerce"
            ).to_numpy(dtype=float)
        elif len(s) == len(rows):
            score_aligned = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        else:
            score_aligned = pd.Series(s, dtype=float).reindex(row_index).to_numpy(dtype=float)
    else:
        array = np.asarray(stability_scores, dtype=float).ravel()
        if len(array) == len(df):
            score_aligned = array[row_index]
        elif len(array) == len(rows):
            score_aligned = array
        else:
            score_aligned = np.full(len(rows), np.nan, dtype=float)

    if labels_present:
        rank_aligned = ranks.reindex(row_index).to_numpy(dtype=float)
        details["rank_alignment"] = "row_index_labels"
    elif "row_pos" in rows.columns:
        row_pos = rows["row_pos"].to_numpy(dtype=int)
        if row_pos.size and (row_pos >= 0).all() and (row_pos < len(ranks)).all():
            rank_aligned = ranks.to_numpy(dtype=float)[row_pos]
            details["rank_alignment"] = "row_pos"
        else:
            rank_aligned = np.full(len(rows), np.nan, dtype=float)
            details["rank_alignment"] = "row_pos_out_of_range"
    else:
        rank_aligned = np.full(len(rows), np.nan, dtype=float)
        details["rank_alignment"] = "none"

    role_col = next(
        (c for c in ("position", "role", "team_position") if c in df.columns), None
    )
    details["role_col"] = role_col
    role_aligned: np.ndarray | None = None
    if role_col is not None:
        roles = (
            df[role_col]
            .astype("string")
            .str.strip()
            .str.upper()
            .fillna("__MISSING__")
        )
        if labels_present:
            role_aligned = roles.reindex(row_index).to_numpy(dtype=object)
        elif details["rank_alignment"] == "row_pos":
            role_aligned = roles.to_numpy(dtype=object)[
                rows["row_pos"].to_numpy(dtype=int)
            ]

    work_data: dict[str, Any] = {
        "player": rows["player_id"].to_numpy(),
        "score": score_aligned,
        "rank": rank_aligned,
    }
    if role_aligned is not None:
        work_data["role"] = role_aligned
    work = pd.DataFrame(work_data)
    work = work[
        work["player"].notna()
        & np.isfinite(work["score"].to_numpy(dtype=float))
        & np.isfinite(work["rank"].to_numpy(dtype=float))
    ]
    details["n_rows"] = int(len(work))
    if work.empty:
        details["reason"] = "no_valid_stability_rows"
        return None, details
    agg: dict[str, Any] = {
        "mean_score": ("score", "mean"),
        "rank": ("rank", "median"),
        "n_games": ("score", "size"),
    }
    if "role" in work.columns:
        agg["role"] = (
            "role",
            lambda values: values.mode().iloc[0] if not values.mode().empty else "__MISSING__",
        )
    per_player = work.groupby("player", sort=False).agg(**agg)
    details["n_players"] = int(len(per_player))
    if len(per_player) < 3:
        details["reason"] = "fewer_than_3_players"
        return None, details
    value = _spearman(
        per_player["mean_score"].to_numpy(dtype=float),
        per_player["rank"].to_numpy(dtype=float),
    )
    if value is None:
        details["reason"] = "constant_player_scores_or_ranks"
    if "role" in per_player.columns:
        by_role: dict[str, float] = {}
        by_role_n: dict[str, int] = {}
        for role_value, group in per_player.groupby("role", sort=False):
            by_role_n[str(role_value)] = int(len(group))
            if len(group) < 3:
                continue
            role_rho = _spearman(
                group["mean_score"].to_numpy(dtype=float),
                group["rank"].to_numpy(dtype=float),
            )
            if role_rho is not None:
                by_role[str(role_value)] = role_rho
        details["by_role"] = by_role
        details["by_role_n_players"] = by_role_n
        if len(by_role) >= 2:
            details["role_stratified_mean"] = _to_float_or_none(
                float(np.mean(list(by_role.values())))
            )
        if per_player["role"].nunique(dropna=True) >= 2:
            role_score_mean = per_player.groupby("role")["mean_score"].transform("mean")
            role_rank_mean = per_player.groupby("role")["rank"].transform("mean")
            details["role_adjusted"] = _spearman(
                (per_player["mean_score"] - role_score_mean).to_numpy(dtype=float),
                (per_player["rank"] - role_rank_mean).to_numpy(dtype=float),
            )
    return _to_float_or_none(value), details


def compute_teacher_fidelity(
    student_scores: Any,
    teacher_scores: Any,
) -> dict[str, float | None]:
    """How closely a Student reproduces teacher scores (R² and Spearman)."""
    result: dict[str, float | None] = {k: None for k in FIDELITY_METRICS}
    student = np.asarray(student_scores, dtype=float).ravel()
    teacher = np.asarray(teacher_scores, dtype=float).ravel()
    if len(student) != len(teacher):
        raise ValueError("student_scores and teacher_scores must have same length")
    mask = np.isfinite(student) & np.isfinite(teacher)
    student, teacher = student[mask], teacher[mask]
    if len(student) < 3:
        return result
    if np.std(student) == 0 or np.std(teacher) == 0:
        return result
    result["teacher_fidelity_r2"] = _to_float_or_none(r2_score(teacher, student))
    result["teacher_fidelity_spearman"] = _spearman(student, teacher)
    return result


# ---------------------------------------------------------------------------
# Evaluation result & main function
# ---------------------------------------------------------------------------


@dataclass
class EvaluationResult:
    model_name: str
    metrics: dict[str, float | None]
    split_half_means: pd.DataFrame | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def metric(self, name: str) -> float | None:
        return self.metrics.get(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "metrics": dict(self.metrics),
            "details": self.details,
        }


def evaluate_predictions(
    model_name: str,
    eval_df: pd.DataFrame,
    scores: Any = None,
    *,
    score_col: str = "score",
    win_prob: Any = None,
    win_prob_col: str = "win_prob",
    teacher_scores: Any = None,
    teacher_col: str = "teacher_score",
    win_col: str | None = None,
    rank_col: str | None = None,
    tier_col: str | None = None,
    player_col: str | None = None,
    match_col: str | None = None,
    team_col: str | None = None,
    stability_split: StabilityEvalSplit | None = None,
    stability_df: pd.DataFrame | None = None,
    stability_scores: Any = None,
    stability_min_matches: int = 25,
    stability_min_players: int = 10,
    train_match_ids: Any = None,
    cohort_col: str | None = None,
    cohort_value: Any = "stability",
    stability_time_col: str = "game_start_timestamp",
    stability_player_col: str = "player_id",
    stability_match_col: str = "match_id",
    n_teammates: int = 4,
    teammate_seed: int | None = None,
    eval_seed: int = 42,
) -> EvaluationResult:
    """Compute all five metric groups for arbitrary model predictions."""
    if not isinstance(eval_df, pd.DataFrame):
        raise TypeError("eval_df must be a pandas DataFrame")
    if eval_df.empty:
        raise ValueError("eval_df is empty")
    if not eval_df.index.is_unique:
        raise ValueError("eval_df index must be unique (call reset_index(drop=True))")

    # --- resolve score / win_prob / teacher -------------------------------
    if scores is None:
        if score_col not in eval_df.columns:
            raise ValueError(
                f"scores is None and column '{score_col}' is not present in eval_df"
            )
        scores = eval_df[score_col]
    score_series = _as_float_series(scores, eval_df.index, "score")

    if win_prob is None and win_prob_col in eval_df.columns:
        win_prob = eval_df[win_prob_col]
    win_prob_series = (
        _as_float_series(win_prob, eval_df.index, "win_prob")
        if win_prob is not None
        else None
    )
    if teacher_scores is None and teacher_col in eval_df.columns:
        teacher_scores = eval_df[teacher_col]
    teacher_series = (
        _as_float_series(teacher_scores, eval_df.index, "teacher_scores")
        if teacher_scores is not None
        else None
    )

    win_name = _resolve_column(eval_df, win_col, ("win", "is_win", "victory", "game_result", "result"))
    player_name = _resolve_column(
        eval_df, player_col, ("player_id", "puuid", "summoner_id", "account_id")
    )
    match_name = _resolve_column(eval_df, match_col, ("match_id", "game_id", "match"))
    team_name = _resolve_column(eval_df, team_col, ("team_id", "team", "team_side", "side"))

    metrics: dict[str, float | None] = {key: None for key in ALL_METRICS}
    details: dict[str, Any] = {
        "n_eval": int(len(eval_df)),
        "eval_seed": int(eval_seed),
    }

    # 1. Win prediction / calibration --------------------------------------
    if win_name is not None and win_prob_series is not None:
        win_metrics = compute_win_metrics(eval_df[win_name].to_numpy(), win_prob_series.to_numpy())
        metrics.update(win_metrics)
        details["win_reason"] = None if win_metrics["win_roc_auc"] is not None else "single_class_or_empty"
    else:
        details["win_reason"] = "missing_win_column_or_win_prob"

    # 2. Rank discrimination ------------------------------------------------
    rank_metrics, rank_details = compute_rank_metrics(
        eval_df, score_series, rank_col=rank_col, player_col=player_name
    )
    metrics.update(rank_metrics)
    details["rank"] = rank_details

    # 3. Split-Half stability ----------------------------------------------
    if stability_df is None:
        stab_frame = eval_df
    else:
        stab_frame = stability_df
    if stability_scores is None:
        stab_score_series = score_series
    elif isinstance(stability_scores, pd.Series):
        if stab_frame.index.isin(stability_scores.index).all():
            # Align by index (safe even if the Series rows are reordered).
            stab_score_series = pd.to_numeric(
                stability_scores.reindex(stab_frame.index), errors="coerce"
            ).astype(float)
            stab_score_series.name = "stability_scores"
        elif len(stability_scores) == len(stab_frame):
            stab_score_series = _as_float_series(
                stability_scores, stab_frame.index, "stability_scores"
            )
        else:
            # allow passing a full-dataset score Series with stability_split only
            stab_score_series = pd.to_numeric(
                stability_scores, errors="coerce"
            ).astype(float)
    else:
        stab_score_series = _as_float_series(
            stability_scores, stab_frame.index, "stability_scores"
        )

    if stability_split is None:
        try:
            stability_split = make_stability_eval(
                stab_frame,
                min_matches=int(stability_min_matches),
                cohort_col=cohort_col,
                cohort_value=cohort_value,
                player_col=stability_player_col,
                match_col=stability_match_col,
                time_col=stability_time_col,
            )
        except (MissingCohortError, KeyError, ValueError) as exc:
            stability_split = None
            details["stability_reason"] = str(exc)

    # Strictly out-of-sample check: no stability match may be in train.
    if train_match_ids is not None and stability_split is not None and not stability_split.rows.empty:
        train_set = {str(v) for v in list(train_match_ids)}
        stability_ids = set(stability_split.rows["match_id"].astype(str).tolist())
        overlap = stability_ids & train_set
        details["stability_out_of_sample_check"] = {
            "checked": True,
            "n_train_match_ids": int(len(train_set)),
            "n_stability_match_ids": int(len(stability_ids)),
            "n_overlap": int(len(overlap)),
            "ok": len(overlap) == 0,
        }
        if overlap:
            sample = sorted(overlap)[:5]
            raise AssertionError(
                f"Stability leakage: {len(overlap)} stability match_id(s) were "
                f"present in train (e.g. {sample})"
            )
    else:
        details["stability_out_of_sample_check"] = {
            "checked": False,
            "reason": "train_match_ids_not_provided_or_empty_stability",
        }

    n_stability_players = (
        int(len(stability_split.player_ids)) if stability_split is not None else 0
    )
    details["n_stability_players"] = n_stability_players
    stability_empty = (
        stability_split is None
        or stability_split.rows.empty
        or n_stability_players < int(stability_min_players)
    )
    if not stability_empty:
        try:
            half_metrics, half_means, half_details = compute_split_half_metrics(
                stability_split, stab_score_series, min_players=int(stability_min_players)
            )
            metrics.update(half_metrics)
            details["stability"] = half_details
        except (KeyError, ValueError) as exc:
            half_means = pd.DataFrame(columns=["player_id", "even_score", "odd_score"])
            details["stability"] = {"reason": str(exc)}
    else:
        half_means = pd.DataFrame(columns=["player_id", "even_score", "odd_score"])
        if stability_split is None and "stability_reason" in details:
            reason = str(details["stability_reason"])
        elif stability_split is None or stability_split.rows.empty:
            reason = "empty_stability_eval"
        else:
            reason = (
                f"fewer_than_{int(stability_min_players)}_stability_players"
                f" (n_players={n_stability_players}, "
                f"min_matches={int(stability_min_matches)})"
            )
        details["stability"] = {
            "reason": reason,
            "n_players": n_stability_players,
            "split_half_r": None,
            "split_half_spearman": None,
        }
        details["stability_reason"] = reason
        warnings.warn(
            "Stability evaluation skipped (split_half_r/split_half_spearman = None): "
            + reason
        )
    if stability_split is not None:
        details["stability_summary"] = stability_split.summary()
    details["stability_reason"] = details.get("stability", {}).get("reason")

    # Long-run player rank quality on the stability cohort (>= min_matches).
    player_rank_rho, player_rank_details = compute_player_rank_spearman(
        stability_split,
        stab_score_series if stability_split is not None else None,
        stab_frame,
        rank_col=rank_col,
        player_col=player_name or "player_id",
    )
    details["player_rank_spearman"] = player_rank_rho
    details["player_rank_spearman_details"] = player_rank_details
    details["player_rank_spearman_by_role"] = player_rank_details.get("by_role", {})
    details["player_rank_spearman_role_adjusted"] = player_rank_details.get(
        "role_adjusted"
    )

    # Within-player sensitivity (win AUC, score std) and main-role stability
    # (autofill stats + on-role chronological Split-Half) on the same cohort.
    diag_metrics, diag_details = compute_stability_diagnostics(
        stability_split,
        stab_score_series if stability_split is not None else None,
        stab_frame,
        win_col=win_name,
    )
    metrics.update(diag_metrics)
    details["stability_diagnostics"] = diag_details

    # 4. Teammate independence --------------------------------------------
    mate_seed = int(teammate_seed if teammate_seed is not None else eval_seed)
    teammate_corr, teammate_details = compute_teammate_corr(
        eval_df,
        score_series,
        match_col=match_name,
        team_col=team_name,
        n_teammates=n_teammates,
        seed=mate_seed,
    )
    metrics["teammate_corr"] = teammate_corr
    within_tier_corr, within_tier_details = compute_within_tier_teammate_corr(
        eval_df,
        score_series,
        tier_col=tier_col,
        match_col=match_name,
        team_col=team_name,
        n_teammates=n_teammates,
        seed=mate_seed,
    )
    metrics["within_tier_teammate_corr"] = within_tier_corr
    teammate_details["within_tier"] = within_tier_details
    details["teammate"] = teammate_details

    # 5. Teacher fidelity (Student distillation) ---------------------------
    if teacher_series is not None:
        fidelity = compute_teacher_fidelity(score_series.to_numpy(), teacher_series.to_numpy())
        metrics.update(fidelity)
        details["fidelity_reason"] = (
            None if fidelity["teacher_fidelity_r2"] is not None else "constant_or_too_few"
        )
    else:
        details["fidelity_reason"] = "no_teacher_scores"

    # 6. Clean test slice: drop every match where ANY player had an AFK
    #    teammate (``had_afk_teammate == True`` by match_id).  Reported in
    #    details only; leaderboard metrics stay on the full frozen test set.
    test_no_afk: dict[str, Any] = {
        "available": False,
        "reason": "missing_had_afk_teammate_column",
        "metrics": {},
    }
    if "had_afk_teammate" in eval_df.columns and match_name is not None:
        afk_flags = _coerce_bool_series(eval_df["had_afk_teammate"])
        match_values = eval_df[match_name]
        flags_frame = pd.DataFrame(
            {
                "match": match_values.to_numpy(),
                "afk": afk_flags.to_numpy(),
            }
        )
        match_has_afk = (
            flags_frame.groupby("match", sort=False)["afk"]
            .transform("any")
            .to_numpy(dtype=bool)
        )
        clean_mask = (~match_has_afk) & match_values.notna().to_numpy()
        n_excluded_rows = int((~clean_mask).sum())
        excluded_matches = (
            int(match_values.loc[~clean_mask].nunique()) if n_excluded_rows else 0
        )
        clean_eval = eval_df.loc[clean_mask]
        test_no_afk = {
            "available": True,
            "reason": None,
            "n_rows": int(len(clean_eval)),
            "n_matches": int(match_values.loc[clean_mask].nunique())
            if len(clean_eval)
            else 0,
            "n_excluded_rows": n_excluded_rows,
            "n_excluded_matches": excluded_matches,
            "metrics": {},
        }
        if len(clean_eval) >= 3:
            clean_metrics: dict[str, float | None] = {}
            clean_scores = score_series.loc[clean_eval.index]
            if win_name is not None and win_prob_series is not None:
                clean_metrics.update(
                    compute_win_metrics(
                        clean_eval[win_name].to_numpy(),
                        win_prob_series.loc[clean_eval.index].to_numpy(),
                    )
                )
            clean_rank, clean_rank_details = compute_rank_metrics(
                clean_eval,
                clean_scores,
                rank_col=rank_col,
                player_col=player_name,
            )
            clean_metrics.update(clean_rank)
            clean_mate, _ = compute_teammate_corr(
                clean_eval,
                clean_scores,
                match_col=match_name,
                team_col=team_name,
                n_teammates=n_teammates,
                seed=mate_seed,
            )
            clean_within, _ = compute_within_tier_teammate_corr(
                clean_eval,
                clean_scores,
                tier_col=tier_col,
                match_col=match_name,
                team_col=team_name,
                n_teammates=n_teammates,
                seed=mate_seed,
            )
            clean_metrics["teammate_corr"] = clean_mate
            clean_metrics["within_tier_teammate_corr"] = clean_within
            test_no_afk["metrics"] = {
                key: _to_float_or_none(val) for key, val in clean_metrics.items()
            }
            test_no_afk["rank"] = clean_rank_details
        elif len(clean_eval) == 0:
            test_no_afk["reason"] = "no_clean_rows"
        else:
            test_no_afk["reason"] = "fewer_than_3_clean_rows"
    details["test_no_afk"] = test_no_afk

    # Normalise metric values (NaN/inf -> None)
    metrics = {key: _to_float_or_none(metrics.get(key)) for key in ALL_METRICS}
    split_half_means = half_means if half_means is not None and len(half_means) else None
    return EvaluationResult(
        model_name=model_name,
        metrics=metrics,
        split_half_means=split_half_means,
        details=details,
    )


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------


def load_leaderboard(leaderboard_path: str | Path | None = None) -> pd.DataFrame:
    """Load reports/leaderboard.csv (empty frame with schema if missing)."""
    path = Path(leaderboard_path) if leaderboard_path is not None else LEADERBOARD_PATH
    if not path.exists():
        return pd.DataFrame(columns=LEADERBOARD_COLUMNS)
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=LEADERBOARD_COLUMNS)
    for column in LEADERBOARD_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    ordered = LEADERBOARD_COLUMNS + [c for c in frame.columns if c not in LEADERBOARD_COLUMNS]
    return frame[ordered]


def update_leaderboard(
    row: Mapping[str, Any],
    leaderboard_path: str | Path | None = None,
    *,
    replace_by_model: bool = True,
) -> pd.DataFrame:
    """Upsert one model row into the leaderboard CSV (atomic write)."""
    path = Path(leaderboard_path) if leaderboard_path is not None else LEADERBOARD_PATH
    raw = dict(row)
    if isinstance(raw.get("metrics"), Mapping):
        nested = dict(raw.pop("metrics"))
        raw = {**raw, **nested}
    model_name = str(raw.get("model_name") or "").strip()
    if not model_name:
        raise ValueError("Leaderboard row requires a non-empty model_name")

    existing = load_leaderboard(path) if path.exists() else pd.DataFrame(columns=LEADERBOARD_COLUMNS)
    # Normalise existing frame columns to canonical + extras.
    extra_cols = [c for c in existing.columns if c not in LEADERBOARD_COLUMNS]
    all_cols = LEADERBOARD_COLUMNS + extra_cols
    if not existing.empty:
        existing = existing.reindex(columns=all_cols)

    defaults: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "run_id": "",
        "experiment_name": "",
        "model_name": model_name,
        "model_type": "",
        "data_source": "",
        "dataset_tag": "",
        "n_train_matches": np.nan,
        "n_train_rows": np.nan,
        "n_val_matches": np.nan,
        "n_test_matches": np.nan,
        "n_stability_players": np.nan,
        "split_seed": np.nan,
        "n_test": np.nan,
        "note": "",
        "report_path": "",
        "experiment_dir": "",
    }
    record: dict[str, Any] = {}
    for column in all_cols:
        if column in raw:
            value = raw[column]
        elif column in defaults:
            value = defaults[column]
        elif column in ALL_METRICS:
            value = np.nan
        else:
            value = np.nan
        if column in _NUMERIC_LEADERBOARD_COLUMNS:
            value = np.nan if value is None else value
            try:
                value = float(value) if column in ALL_METRICS else value
            except (TypeError, ValueError):
                value = np.nan
            if isinstance(value, float) and np.isnan(value):
                value = np.nan
        else:
            if value is None or (isinstance(value, float) and np.isnan(value)):
                value = ""
        record[column] = value
    new_row = pd.DataFrame([record], columns=all_cols)

    frames = []
    if not existing.empty:
        filtered = existing
        if replace_by_model:
            replace_mask = filtered["model_name"].astype(str) == model_name
            # A model_name is unique per experiment (e.g. the CPI benchmark is
            # logged both as 00_cpi_benchmark and as a scaling-study reference);
            # only upsert rows of the same experiment.
            if "experiment_name" in filtered.columns and "experiment_name" in new_row.columns:
                existing_experiment = (
                    filtered["experiment_name"].astype("string").fillna("").astype(str)
                )
                replace_mask &= existing_experiment == str(
                    new_row["experiment_name"].iloc[0] or ""
                )
            # Real-data runs share model_name with the synthetic demo rows
            # (e.g. baseline_logreg).  Never overwrite SYNTHETIC DEMO rows with
            # a real-data run: only rows from the same kind of source (demo vs
            # real) are upserted.
            if "data_source" in filtered.columns and "data_source" in new_row.columns:
                existing_source = (
                    filtered["data_source"].astype("string").fillna("").astype(str)
                )
                new_source = str(new_row["data_source"].iloc[0] or "")
                existing_demo = existing_source.str.contains(
                    "SYNTHETIC DEMO", case=False, regex=False
                )
                new_demo = "SYNTHETIC DEMO" in new_source.upper()
                if new_demo:
                    replace_mask &= existing_demo & existing_source.str.strip().eq(
                        new_source.strip()
                    )
                else:
                    replace_mask &= ~existing_demo
            filtered = filtered[~replace_mask]
        frames.append(filtered)
    frames.append(new_row)
    combined = pd.concat(frames, ignore_index=True)
    # Sort: best win ROC-AUC first, then rank Spearman; missing metrics last.
    sort_auc = pd.to_numeric(combined["win_roc_auc"], errors="coerce")
    sort_rank = pd.to_numeric(combined["rank_spearman"], errors="coerce")
    combined = combined.assign(_sort_auc=sort_auc, _sort_rank=sort_rank)
    combined = combined.sort_values(
        ["_sort_auc", "_sort_rank", "model_name"],
        ascending=[False, False, True],
        na_position="last",
        kind="mergesort",
    ).drop(columns=["_sort_auc", "_sort_rank"]).reset_index(drop=True)
    combined = combined[all_cols]

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    combined.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)
    return combined


# ---------------------------------------------------------------------------
# Validation Harness
# ---------------------------------------------------------------------------


@dataclass
class HarnessRunResult:
    result: EvaluationResult
    run_id: str
    figures: dict[str, Path] = field(default_factory=dict)
    run_info: Any | None = None
    leaderboard_row: dict[str, Any] = field(default_factory=dict)


class ValidationHarness:
    """Single entry point: metrics + figures + tracking + leaderboard."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        *,
        leaderboard_path: str | Path | None = None,
        seed: int = 42,
        data_source: str | None = None,
        tracker: Any | None = None,
    ) -> None:
        self.root = Path(workspace_root).resolve() if workspace_root else ML_LAB_ROOT
        self.leaderboard_path = (
            Path(leaderboard_path)
            if leaderboard_path is not None
            else self.root / "reports" / "leaderboard.csv"
        )
        self.seed = int(seed)
        self.data_source = data_source
        self.tracker = tracker

    # -- helpers -----------------------------------------------------------
    def _build_leaderboard_row(
        self,
        result: EvaluationResult,
        *,
        model_type: str,
        experiment_name: str,
        note: str,
        n_eval: int,
        run_id: str,
        report_path: str,
        experiment_dir: str,
        timestamp: str,
        split_seed: int | None,
        data_source: str | None,
        dataset_tag: str | None = None,
        n_train_matches: int | None = None,
        n_train_rows: int | None = None,
        n_val_matches: int | None = None,
        n_test_matches: int | None = None,
        n_stability_players: int | None = None,
    ) -> dict[str, Any]:
        return {
            "timestamp": timestamp,
            "run_id": run_id,
            "experiment_name": experiment_name,
            "model_name": result.model_name,
            "model_type": model_type,
            "data_source": data_source or "",
            "dataset_tag": dataset_tag or "",
            "n_train_matches": n_train_matches,
            "n_train_rows": n_train_rows,
            "n_val_matches": n_val_matches,
            "n_test_matches": n_test_matches,
            "n_stability_players": n_stability_players,
            "split_seed": split_seed if split_seed is not None else self.seed,
            "n_test": n_eval,
            **result.metrics,
            "note": note,
            "report_path": report_path,
            "experiment_dir": experiment_dir,
        }

    def evaluate(
        self,
        model_name: str,
        eval_df: pd.DataFrame,
        scores: Any = None,
        *,
        win_prob: Any = None,
        teacher_scores: Any = None,
        model_type: str = "generic",
        experiment_name: str = "adhoc",
        note: str = "",
        run_id: str = "",
        split_seed: int | None = None,
        data_source: str | None = None,
        dataset_tag: str | None = None,
        n_train_matches: int | None = None,
        n_train_rows: int | None = None,
        n_val_matches: int | None = None,
        n_test_matches: int | None = None,
        n_stability_players: int | None = None,
        update_table: bool = True,
        **eval_kwargs: Any,
    ) -> EvaluationResult:
        """Compute metrics and upsert a leaderboard row (no tracker/plots)."""
        eval_kwargs.setdefault("eval_seed", self.seed)
        result = evaluate_predictions(
            model_name,
            eval_df,
            scores,
            win_prob=win_prob,
            teacher_scores=teacher_scores,
            **eval_kwargs,
        )
        if update_table:
            if n_stability_players is None:
                n_stability_players = result.details.get(
                    "n_stability_players"
                ) or (result.details.get("stability_summary") or {}).get("n_players")
            row = self._build_leaderboard_row(
                result,
                model_type=model_type,
                experiment_name=experiment_name,
                note=note,
                n_eval=len(eval_df),
                run_id=run_id,
                report_path="",
                experiment_dir="",
                timestamp=utc_now_iso(),
                split_seed=split_seed,
                data_source=data_source if data_source is not None else self.data_source,
                dataset_tag=dataset_tag,
                n_train_matches=n_train_matches,
                n_train_rows=n_train_rows,
                n_val_matches=n_val_matches,
                n_test_matches=n_test_matches,
                n_stability_players=n_stability_players,
            )
            update_leaderboard(row, self.leaderboard_path, replace_by_model=True)
        return result

    # -- full pipeline -----------------------------------------------------
    def run(
        self,
        model_name: str,
        eval_df: pd.DataFrame,
        scores: Any = None,
        *,
        win_prob: Any = None,
        teacher_scores: Any = None,
        model_type: str = "generic",
        experiment_name: str = "adhoc",
        note: str = "",
        config: Mapping[str, Any] | None = None,
        tracker: Any | None = None,
        model: Any = None,
        artifacts: Mapping[str, Any] | None = None,
        extra_figures: Sequence[str | Path] | None = None,
        feature_importance: pd.DataFrame | None = None,
        timeline: Any | None = None,
        make_plots: bool = True,
        figure_dir: str | Path | None = None,
        plot_title: str | None = None,
        split_seed: int | None = None,
        data_source: str | None = None,
        dataset_tag: str | None = None,
        n_train_matches: int | None = None,
        n_train_rows: int | None = None,
        n_val_matches: int | None = None,
        n_test_matches: int | None = None,
        n_stability_players: int | None = None,
        run_id: str | None = None,
        details: Mapping[str, Any] | None = None,
        update_table: bool = True,
        **eval_kwargs: Any,
    ) -> HarnessRunResult:
        """Evaluate, plot, track (config/metrics/artifacts/log) and upsert."""
        eval_kwargs.setdefault("eval_seed", self.seed)
        result = evaluate_predictions(
            model_name,
            eval_df,
            scores,
            win_prob=win_prob,
            teacher_scores=teacher_scores,
            **eval_kwargs,
        )
        merged_details = dict(result.details)
        if details:
            merged_details.update(dict(details))
        result.details = merged_details

        # Resolve optional split/scaling metadata from details/config when
        # not passed explicitly (keeps leaderboard/log columns populated).
        meta_sources: dict[str, Any] = {}
        cfg_dict = dict(config or {})
        for key, value in cfg_dict.items():
            if isinstance(value, Mapping):
                for nested_key, nested_value in value.items():
                    if nested_key not in {"seed", "target_col", "group_col", "rank_col"}:
                        meta_sources.setdefault(nested_key, nested_value)
            meta_sources.setdefault(key, value)
        meta_sources.update({k: v for k, v in merged_details.items() if k not in meta_sources})
        stab_summary = merged_details.get("stability_summary") or {}

        def _resolve_meta(name: str, current: Any) -> Any:
            if current is not None:
                return current
            for source in (merged_details, meta_sources, cfg_dict):
                if source.get(name) is not None:
                    return source.get(name)
            if name == "n_stability_players":
                return (
                    merged_details.get("n_stability_players")
                    if merged_details.get("n_stability_players") is not None
                    else stab_summary.get("n_players")
                )
            return None

        dataset_tag = _resolve_meta("dataset_tag", dataset_tag)
        n_train_matches = _resolve_meta("n_train_matches", n_train_matches)
        n_train_rows = _resolve_meta("n_train_rows", n_train_rows)
        n_val_matches = _resolve_meta("n_val_matches", n_val_matches)
        n_test_matches = _resolve_meta("n_test_matches", n_test_matches)
        n_stability_players = _resolve_meta("n_stability_players", n_stability_players)

        # --- standard figures --------------------------------------------
        figures: dict[str, Path] = {}
        if make_plots:
            figures.update(
                self._make_plots(
                    model_name=model_name,
                    eval_df=eval_df,
                    scores=scores,
                    win_prob=win_prob,
                    result=result,
                    feature_importance=feature_importance,
                    timeline=timeline,
                    figure_dir=Path(figure_dir)
                    if figure_dir is not None
                    else self.root / "reports" / "figures" / slugify(experiment_name),
                    plot_title=plot_title or model_name,
                    eval_kwargs=eval_kwargs,
                )
            )
        if extra_figures:
            for path in extra_figures:
                p = Path(path)
                if p.exists():
                    figures[p.stem] = p
                else:
                    warnings.warn(f"Extra figure does not exist and was skipped: {p}")

        # --- tracker ------------------------------------------------------
        tracker_obj = tracker if tracker is not None else self.tracker
        run_info = None
        resolved_data_source = (
            data_source if data_source is not None else (self.data_source or "")
        )
        if tracker_obj is not None:
            run_info = tracker_obj.log_run(
                model_name=model_name,
                experiment_name=experiment_name,
                model_type=model_type,
                metrics=dict(result.metrics),
                details=dict(result.details),
                config=dict(config) if config is not None else {},
                note=note,
                figures=list(figures.values()),
                model=model,
                artifacts=artifacts,
                run_id=run_id,
                data_source=resolved_data_source,
                dataset_tag=dataset_tag,
                n_train_matches=n_train_matches,
                n_train_rows=n_train_rows,
                n_val_matches=n_val_matches,
                n_test_matches=n_test_matches,
                n_stability_players=n_stability_players,
            )
            resolved_run_id = run_info.run_id
            report_path = run_info.report_rel
            experiment_dir = f"experiments/{run_info.run_dir.name}"
            timestamp = run_info.timestamp
        else:
            resolved_run_id = run_id or (
                datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
            )
            report_path = ""
            experiment_dir = ""
            timestamp = utc_now_iso()

        row = self._build_leaderboard_row(
            result,
            model_type=model_type,
            experiment_name=experiment_name,
            note=note,
            n_eval=len(eval_df),
            run_id=resolved_run_id,
            report_path=report_path,
            experiment_dir=experiment_dir,
            timestamp=timestamp,
            split_seed=split_seed,
            data_source=resolved_data_source,
            dataset_tag=dataset_tag,
            n_train_matches=n_train_matches,
            n_train_rows=n_train_rows,
            n_val_matches=n_val_matches,
            n_test_matches=n_test_matches,
            n_stability_players=n_stability_players,
        )
        if update_table:
            update_leaderboard(row, self.leaderboard_path, replace_by_model=True)
        return HarnessRunResult(
            result=result,
            run_id=resolved_run_id,
            figures=figures,
            run_info=run_info,
            leaderboard_row=row,
        )

    def _make_plots(
        self,
        *,
        model_name: str,
        eval_df: pd.DataFrame,
        scores: Any,
        win_prob: Any,
        result: EvaluationResult,
        feature_importance: pd.DataFrame | None,
        timeline: Any | None,
        figure_dir: Path,
        plot_title: str,
        eval_kwargs: Mapping[str, Any],
    ) -> dict[str, Path]:
        from . import plotting  # lazy import keeps metric-only usage light

        figure_dir.mkdir(parents=True, exist_ok=True)
        slug = slugify(model_name)
        figures: dict[str, Path] = {}

        plot_df = eval_df.copy()
        if scores is None:
            score_col = eval_kwargs.get("score_col", "score")
        else:
            score_col = "score"
            array = (
                pd.to_numeric(scores.to_numpy(), errors="coerce")
                if isinstance(scores, pd.Series)
                else np.asarray(scores, dtype=float).ravel()
            )
            plot_df["score"] = np.asarray(array, dtype=float)
        if win_prob is not None and "win_prob" not in plot_df.columns:
            array = (
                pd.to_numeric(win_prob.to_numpy(), errors="coerce")
                if isinstance(win_prob, pd.Series)
                else np.asarray(win_prob, dtype=float).ravel()
            )
            plot_df["win_prob"] = np.asarray(array, dtype=float)

        title = f"{plot_title}: "

        # 1) score distribution by rank
        try:
            path = figure_dir / f"{slug}_score_distribution.png"
            figures[path.stem] = plotting.plot_score_distribution(
                plot_df,
                score_col=score_col,
                rank_col=eval_kwargs.get("rank_col"),
                out_path=path,
                title=title + "score distribution by rank",
            )
        except Exception as exc:  # pragma: no cover - optional plot
            warnings.warn(f"Score distribution plot skipped: {exc}")

        # 2) calibration curve
        win_name = _resolve_column(
            plot_df, eval_kwargs.get("win_col"), ("win", "is_win", "victory")
        )
        if win_name is not None and "win_prob" in plot_df.columns:
            try:
                path = figure_dir / f"{slug}_calibration.png"
                figures[path.stem] = plotting.plot_calibration_curve(
                    plot_df,
                    y_true=win_name,
                    y_prob="win_prob",
                    out_path=path,
                    title=title + "calibration (reliability diagram)",
                )
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"Calibration plot skipped: {exc}")

        # 3) Split-Half scatter
        if result.split_half_means is not None and len(result.split_half_means) >= 2:
            try:
                path = figure_dir / f"{slug}_split_half.png"
                figures[path.stem] = plotting.plot_split_half_scatter(
                    result.split_half_means,
                    out_path=path,
                    title=title + "Split-Half stability (even vs odd games)",
                    r=result.metrics.get("split_half_r"),
                    rho=result.metrics.get("split_half_spearman"),
                )
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"Split-Half plot skipped: {exc}")

        # 4) top features (SHAP/EBM/tree/linear importance frame)
        if feature_importance is not None and len(feature_importance) > 0:
            try:
                path = figure_dir / f"{slug}_top20_features.png"
                label = None
                if hasattr(feature_importance, "attrs"):
                    label = feature_importance.attrs.get("importance_label")
                figures[path.stem] = plotting.plot_top_features(
                    feature_importance,
                    out_path=path,
                    top_n=20,
                    title=title + "top features",
                    value_label=label,
                )
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"Top features plot skipped: {exc}")

        # 5) timeline / Eval Bar template for VAEP-like models
        if timeline is not None:
            try:
                path = figure_dir / f"{slug}_timeline.png"
                if isinstance(timeline, Mapping):
                    timeline_df = timeline.get("timeline", timeline.get("df"))
                    events = timeline.get("events")
                elif isinstance(timeline, tuple) and len(timeline) == 2:
                    timeline_df, events = timeline
                else:
                    timeline_df, events = timeline, None
                figures[path.stem] = plotting.plot_win_probability_timeline(
                    timeline_df,
                    events=events,
                    out_path=path,
                    title=title + "win probability timeline",
                )
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"Timeline plot skipped: {exc}")
        return figures
