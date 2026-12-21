"""Feature preprocessing, rank helpers and anti-leakage rules.

The lab treats every row as one player in one match.  A model may only see
columns that describe that player's in-game performance; outcome labels,
teacher/benchmark outputs, identifiers, rank labels and cross-match aggregates
are forbidden and are filtered out by :func:`select_feature_columns`.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Rank / tier helpers (Iron=1 ... Challenger=10)
# ---------------------------------------------------------------------------

TIER_ORDER: tuple[str, ...] = (
    "Iron",
    "Bronze",
    "Silver",
    "Gold",
    "Platinum",
    "Emerald",
    "Diamond",
    "Master",
    "Grandmaster",
    "Challenger",
)
RANK_LABELS: dict[int, str] = {i + 1: name for i, name in enumerate(TIER_ORDER)}
TIER_TO_RANK: dict[str, int] = {name.lower(): i + 1 for i, name in enumerate(TIER_ORDER)}
TIER_TO_RANK.update(
    {
        "plat": 5,
        "gm": 9,
        "grand master": 9,
        "grand_master": 9,
        "grand-master": 9,
        "chall": 10,
    }
)

_RANK_CANDIDATES: tuple[str, ...] = (
    "player_rank",
    "rank_tier",
    "tier_index",
    "tier_numeric",
    "tier_label",
    "tier",
    "player_tier",
    "summoner_tier",
    "rank",
)


def tier_to_rank(value: Any) -> float:
    """Convert a tier name or 1..10 rank into float rank (NaN if unknown)."""
    if value is None:
        return float("nan")
    if isinstance(value, (bool, np.bool_)):
        return float("nan")
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if np.isnan(number):
            return float("nan")
        if 1 <= number <= 10 and float(number).is_integer():
            return number
        return float("nan")
    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "unknown", "unranked", "—", "-"}:
        return float("nan")
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # numeric strings ("3", "7.0")
    try:
        number = float(text)
        if 1 <= number <= 10 and float(number).is_integer():
            return number
        return float("nan")
    except ValueError:
        pass
    # exact alias or "diamond ii", "platinum 3", "grand master"
    for alias in sorted(TIER_TO_RANK, key=len, reverse=True):
        if text == alias or text.startswith(alias + " "):
            return float(TIER_TO_RANK[alias])
    # fallback: first tier token contained in the string
    for alias in sorted(TIER_TO_RANK, key=len, reverse=True):
        if re.search(rf"(^|\s){re.escape(alias)}(\s|$)", text):
            return float(TIER_TO_RANK[alias])
    return float("nan")


def resolve_player_rank(df: pd.DataFrame, rank_col: str | None = None) -> pd.Series:
    """Return a float Series with player rank 1..10 (NaN where unknown)."""
    if rank_col is not None:
        if rank_col not in df.columns:
            raise KeyError(f"Rank column '{rank_col}' not found in DataFrame")
        series = df[rank_col]
    else:
        column = next((c for c in _RANK_CANDIDATES if c in df.columns), None)
        if column is None:
            return pd.Series(np.nan, index=df.index, dtype="float64", name="player_rank")
        series = df[column]
    if pd.api.types.is_bool_dtype(series):
        return pd.Series(np.nan, index=df.index, dtype="float64", name="player_rank")
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce").astype(float)
        valid = numeric.between(1, 10) & (numeric % 1 == 0)
        return numeric.where(valid, np.nan).rename("player_rank")
    mapped = series.map(tier_to_rank).astype(float)
    return mapped.rename("player_rank")


def rank_label(rank: Any) -> str:
    """1..10 -> 'Iron'..'Challenger' (pretty fallback for unknown)."""
    try:
        number = int(round(float(rank)))
    except (TypeError, ValueError):
        return "Unknown"
    return RANK_LABELS.get(number, "Unknown")


# ---------------------------------------------------------------------------
# Anti-leakage rules
# ---------------------------------------------------------------------------


class LeakageError(ValueError):
    """Raised when a forbidden (leaky) column is passed to a model."""


TARGET_COLUMN = "win"

# Exact column names (lower-cased) that must never reach a model.
LEAKY_COLUMNS: frozenset[str] = frozenset(
    {
        # 1. Target / outcome / winner columns
        "win",
        "is_win",
        "won",
        "victory",
        "result",
        "game_result",
        "match_result",
        "match_outcome",
        "outcome",
        "winner",
        "winning_team",
        "winner_team",
        "team_win",
        "blue_win",
        "red_win",
        "radiant_win",
        # 2. Outcome-derived rewards / ranked progression
        "lp",
        "lp_gain",
        "lp_change",
        "lp_delta",
        "lp_earned",
        "league_points",
        "rank_change",
        "rank_delta",
        "mmr_change",
        "promotion",
        "demotion",
        "win_streak",
        "loss_streak",
        "streak",
        # 3. Benchmark / teacher / student outputs and derived columns
        "cpi",
        "cpi_score",
        "cpi_reason",
        "cpi_laning",
        "cpi_economy",
        "cpi_combat",
        "cpi_discipline",
        "cpi_objectives",
        "weak_link_pen",
        "team_context_adj",
        "teacher_score",
        "teacher_prob",
        "student_score",
        "score",
        "win_prob",
        "prediction",
        "pred_proba",
        "y_true",
        "y_pred",
        # 4. Identifiers, timestamps, split / cohort metadata
        "match_id",
        "game_id",
        "player_id",
        "puuid",
        "summoner_id",
        "account_id",
        "summoner_name",
        "team_id",
        "team",
        "team_side",
        "side",
        "participant_id",
        "champion_id",
        "seed_puuid",
        "seed_tier",
        "row_id",
        "row_index",
        "row_pos",
        "game_start_timestamp",
        "game_creation",
        "game_end_timestamp",
        "game_version",
        "patch",
        "split",
        "fold",
        "fold_id",
        "is_train",
        "is_val",
        "is_test",
        "cohort",
        "stability_cohort",
        "is_stability_cohort",
        "player_cohort",
        "parity",
        # 5. Rank labels (evaluation targets, not model inputs)
        "player_rank",
        "rank",
        "rank_tier",
        "rank_score",
        "ranked_tier",
        "tier",
        "tier_index",
        "tier_numeric",
        "tier_label",
        "avg_tier_numeric",
        "player_tier",
        "summoner_tier",
        # Raw end-of-game totals / final structures: direct win proxies / snowball
        # outcomes.  Use duration/context-normalised features (gpm, cspm, ...) instead.
        "gold_earned",
        "nexus",
        "nexus_destroyed",
        "nexus_taken",
        "towers_destroyed",
        "towers_lost",
        "inhibs_destroyed",
        "inhibs_lost",
        "inhibitors_destroyed",
        "inhibitors_lost",
        # 6. Aggregates computed across matches (cross-match leakage)
        "games_played",
        "matches_played",
        "total_games",
        "career_games",
        "player_career_games",
        "wins",
        "losses",
        "win_rate",
        "winrate",
    }
)

LEAKY_PREFIXES: tuple[str, ...] = (
    "cpi_",
    "target_",
    "label_",
    "leak_",
    "teacher_",
    "benchmark_",
    "post_match_",
    "future_",
    "post_",
)

LEAKY_SUFFIXES: tuple[str, ...] = (
    "_at_31",  # conditional late-game snapshot; encodes match state / win
    "_post_match",
    "_after_match",
    "_career",
    "_all_time",
)

LEAKY_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^_?win($|_(rate|prob|probability|pct|share|flag|label|target))$"),
    re.compile(r"^_?is_win$"),
    re.compile(r"^_?is_victory$"),
    re.compile(r"^_?(player|summoner|account)_(avg|mean|total|career)_"),
    re.compile(r"^_?career_"),
    re.compile(r"^_?all_time_"),
    re.compile(r"^_?future_"),
    re.compile(r"^_?teacher(_|$)"),
    re.compile(r"^_?cpi(_|$)"),
    re.compile(r"^_?(seed_|avg_|player_)?tier(_|$)"),
    re.compile(r"^_?(nexus|inhibs?|inhibitors?|towers?)(_|$)"),
)


def is_leaky_column(column: Any) -> bool:
    """True when *column* is forbidden as a model feature."""
    name = str(column).strip()
    lowered = name.lower()
    if lowered in LEAKY_COLUMNS:
        return True
    if lowered.startswith(LEAKY_PREFIXES):
        return True
    if lowered.endswith(LEAKY_SUFFIXES):
        return True
    return any(pattern.search(lowered) for pattern in LEAKY_REGEXES)


def find_leaky_columns(columns: Iterable[Any]) -> list[str]:
    """Return all forbidden column names in *columns* (order preserved)."""
    seen: set[str] = set()
    found: list[str] = []
    for column in columns:
        name = str(column)
        if name not in seen and is_leaky_column(name):
            seen.add(name)
            found.append(name)
    return found


def assert_no_leaky_columns(columns: Iterable[Any]) -> None:
    """Raise :class:`LeakageError` if any forbidden column is present."""
    leaky = find_leaky_columns(columns)
    if leaky:
        raise LeakageError(
            "Leaky/forbidden columns cannot be used as model features: "
            + ", ".join(leaky)
            + ". See docs/ANTI_LEAKAGE_RULES.md and src/features.py."
        )


# ---------------------------------------------------------------------------
# Feature selection & preprocessing
# ---------------------------------------------------------------------------


def _existing_categoricals(df: pd.DataFrame, categorical_features: Sequence[str] | None) -> list[str]:
    result: list[str] = []
    for column in categorical_features or []:
        if column in df.columns:
            if column not in result:
                result.append(column)
        else:
            warnings.warn(
                f"Categorical feature '{column}' is not in the DataFrame and was skipped.",
                stacklevel=2,
            )
    return result


def select_feature_columns(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    categorical_features: Sequence[str] | None = None,
    target_col: str = TARGET_COLUMN,
    extra_exclude: Iterable[str] = (),
) -> list[str]:
    """Choose model features while enforcing the anti-leakage policy.

    If *feature_cols* is ``None`` all numeric/bool columns plus declared
    categorical columns are selected.  Leaky columns, identifiers, targets,
    rank labels and ``extra_exclude`` are always removed / rejected.
    """
    cats = _existing_categoricals(df, categorical_features)
    exclude = set(extra_exclude or ()) | {target_col}
    if feature_cols is not None:
        requested = list(feature_cols)
        # Report forbidden columns (even if absent) before missing-column errors.
        assert_no_leaky_columns(requested)
        cols: list[str] = []
        for column in requested:
            if column not in df.columns:
                raise KeyError(f"Feature column '{column}' not found in DataFrame")
            if column not in cols:
                cols.append(column)
    else:
        cat_set = set(cats)
        cols = []
        for column in df.columns:
            if column in exclude:
                continue
            if is_leaky_column(column):
                continue
            if column in cat_set:
                cols.append(column)
            elif pd.api.types.is_numeric_dtype(df[column]) or pd.api.types.is_bool_dtype(
                df[column]
            ):
                cols.append(column)
    assert_no_leaky_columns(cols)
    forbidden_exclusions = [c for c in cols if c in exclude]
    if forbidden_exclusions:
        raise LeakageError(
            "Excluded/target columns cannot be used as features: "
            + ", ".join(forbidden_exclusions)
        )
    if not cols:
        raise ValueError("No usable feature columns found.")
    return cols


def split_feature_types(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    categorical_features: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return ``(numeric_cols, categorical_cols)`` preserving column order."""
    declared = set(categorical_features or [])
    numeric: list[str] = []
    categorical: list[str] = []
    for column in feature_cols:
        dtype = df[column].dtype
        if column in declared or pd.api.types.is_object_dtype(dtype) or isinstance(
            dtype, pd.CategoricalDtype
        ) or pd.api.types.is_string_dtype(dtype):
            categorical.append(column)
        else:
            numeric.append(column)
    return numeric, categorical


def prepare_feature_frame(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    categorical_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return an sklearn-ready copy with clean numeric / string columns."""
    numeric_cols, categorical_cols = split_feature_types(
        df, feature_cols, categorical_features
    )
    work = pd.DataFrame(index=df.index)
    for column in numeric_cols:
        work[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
    for column in categorical_cols:
        values = df[column].astype("object")
        values = values.where(values.notna(), "__missing__")
        work[column] = values.astype(str)
    return work[list(feature_cols)]


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] = (),
    *,
    scale_numeric: bool = True,
    add_missing_indicator: bool = True,
    one_hot_min_frequency: int | None = 30,
) -> ColumnTransformer:
    """Build a ColumnTransformer: median-impute + scale, one-hot categories."""
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_features:
        steps: list[tuple[str, Any]] = [
            (
                "imputer",
                SimpleImputer(strategy="median", add_indicator=add_missing_indicator),
            )
        ]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric_features))

    if categorical_features:
        try:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=one_hot_min_frequency,
                sparse_output=False,
            )
        except TypeError:  # pragma: no cover - older sklearn
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=one_hot_min_frequency,
                sparse=False,
            )
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("onehot", encoder),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_features))

    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_feature_pipeline(
    estimator: Any,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] = (),
    *,
    scale_numeric: bool = True,
    add_missing_indicator: bool = True,
    one_hot_min_frequency: int | None = 30,
) -> Pipeline:
    """Wrap a classifier/regressor with the standard feature preprocessor."""
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
        scale_numeric=scale_numeric,
        add_missing_indicator=add_missing_indicator,
        one_hot_min_frequency=one_hot_min_frequency,
    )
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


# ---------------------------------------------------------------------------
# Feature importance helpers (SHAP/EBM/tree/linear friendly)
# ---------------------------------------------------------------------------


def _clean_feature_name(name: str) -> str:
    return re.sub(r"^(num|cat)__", "", str(name))


def extract_feature_importance(
    fitted_pipeline: Pipeline,
    top_n: int | None = 20,
) -> pd.DataFrame:
    """Extract built-in feature importance / coefficients from a pipeline.

    Returns DataFrame(columns=[feature, importance, signed_importance]) sorted
    by importance descending.  ``df.attrs["importance_label"]`` describes the
    measure (e.g. "LightGBM gain" or "|standardized coefficient|").
    """
    preprocessor = None
    for step_name in ("preprocess", "prep", "preprocessor"):
        if step_name in fitted_pipeline.named_steps:
            preprocessor = fitted_pipeline.named_steps[step_name]
            break
    model = fitted_pipeline.named_steps.get("model") or fitted_pipeline.steps[-1][1]
    if preprocessor is None:
        raise ValueError("Pipeline has no preprocessing step.")
    names = [_clean_feature_name(n) for n in preprocessor.get_feature_names_out()]

    signed: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(getattr(model, "feature_importances_"), dtype=float).ravel()
        label = "feature importance"
        if hasattr(model, "booster_"):
            try:
                values = np.asarray(
                    model.booster_.feature_importance(importance_type="gain"), dtype=float
                )
                label = "LightGBM gain"
            except Exception:  # pragma: no cover - defensive
                pass
    elif hasattr(model, "coef_"):
        coef = np.asarray(getattr(model, "coef_"), dtype=float)
        coef = coef[0] if coef.ndim > 1 else coef
        signed = np.asarray(coef, dtype=float).ravel()
        values = np.abs(signed)
        label = "|standardized coefficient|"
    elif hasattr(model, "feature_importances"):
        values = np.asarray(model.feature_importances, dtype=float).ravel()
        label = "feature importance"
    else:
        raise TypeError(
            f"Model {type(model).__name__} exposes neither feature_importances_ nor coef_. "
            "Use permutation_feature_importance() or a SHAP/EBM importance DataFrame."
        )
    if len(values) != len(names):
        raise ValueError(
            f"Feature importance length mismatch: {len(values)} values vs {len(names)} names"
        )
    frame = pd.DataFrame({"feature": names, "importance": values})
    if signed is not None:
        frame["signed_importance"] = signed
    else:
        frame["signed_importance"] = np.nan
    frame = (
        frame.sort_values(["importance", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    if top_n is not None:
        frame = frame.head(int(top_n)).reset_index(drop=True)
    frame.attrs["importance_label"] = label
    return frame


def permutation_feature_importance(
    fitted_pipeline: Pipeline,
    X: pd.DataFrame,
    y: Any,
    *,
    scoring: str = "roc_auc",
    n_repeats: int = 5,
    seed: int = 42,
    n_jobs: int = 1,
    top_n: int | None = 20,
) -> pd.DataFrame:
    """Model-agnostic permutation importance on raw input columns."""
    result = permutation_importance(
        fitted_pipeline,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=n_jobs,
    )
    frame = pd.DataFrame(
        {
            "feature": list(X.columns),
            "importance": result.importances_mean,
            "importance_std": result.importances_std,
            "signed_importance": np.nan,
        }
    ).sort_values(["importance", "feature"], ascending=[False, True])
    if top_n is not None:
        frame = frame.head(int(top_n))
    frame = frame.reset_index(drop=True)
    frame.attrs["importance_label"] = f"permutation importance ({scoring})"
    return frame
