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

from .role_features import ROLE_Z_BASE_COLUMNS, ROLE_Z_FEATURES
from .timeline_features import TIMELINE_EARLY_FEATURES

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


# ---------------------------------------------------------------------------
# Stage 2 clean_individual policy: team / outcome proxies and meta leaks
# ---------------------------------------------------------------------------

# Columns describing team-level outcome context, final end-of-game totals or
# match metadata.  They were the source of Stage 1's win-AUC 0.985 /
# teammate_corr 0.97 artefact and must never enter a clean individual model.
TEAM_AND_OUTCOME_PROXIES: frozenset[str] = frozenset(
    {
        # Team sums / diffs / shares
        "has_team_bounties",
        "team_bounties_total",
        "team_kill_bounties_total",
        "teammates_bounties_total",
        "teammates_bounties_with_me",
        "teammates_bounties_without_me",
        "team_bounties_with_me",
        "team_bounties_without_me",
        "team_objective_bounties_total",
        "team_kill_bounties_count",
        "teammates_bounties_with_me_count",
        "teammates_bounties_without_me_count",
        "team_gold_diff_at_15",
        "team_kills_at_15",
        "team_deaths_at_15",
        "top_gold_diff_at_15",
        "jungle_gold_diff_at_15",
        "mid_gold_diff_at_15",
        "bottom_gold_diff_at_15",
        "support_gold_diff_at_15",
        "team_gold_pct",
        "team_damage_pct",
        # Final slots / raw end-of-game totals (normalised versions live in X)
        "item0",
        "item1",
        "item2",
        "item3",
        "item4",
        "item5",
        "item6",
        "item7",
        "kills",
        "deaths",
        "assists",
        "kda",
        "gold_earned",
        "cs",
        "damage_to_champions",
        "damage_to_turrets",
        "damage_taken",
        "damage_self_mitigated",
        "total_cc_dealt_sec",
        "time_ccing_others",
        "vision_score",
        "wards_placed",
        "wards_cleared",
        "control_wards_bought",
        "gpm",
        "turret_plates_taken",
        "opp_turret_plates_taken",
        # Meta / patch / rune leaks
        "reached_31m",
        "queue_id",
        "duration_seconds",
        "primary_rune_id",
        "primary_rune",
        "champion_id",
        "summoner_spell_1",
        "summoner_spell_2",
        "patch",
        "game_version",
        "game_mode",
        "seed_tier",
    }
)

TEAM_AND_OUTCOME_PROXY_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^item[0-7]$"),
    re.compile(r"bounties.*_count$"),
    re.compile(r"^(top|jungle|mid|bottom|support)_gold_diff_at_15$"),
)

# Stage 2.5 early-clean regime: late / result-contaminated features removed so
# that within-tier teammate correlation measures true team dependence rather
# than late-game snowball / bounty artefacts.
EARLY_CLEAN_EXCLUDE: frozenset[str] = frozenset(
    {
        "turret_dpm",
        "bounties_given",
        "bounties_collected",
        "team_bounties_presence_pct",
    }
)

# New Stage 2.5 clean features derived from the 20k extract (all 0-15m or
# process metrics; no team sums / end-of-game raw totals).
STAGE25_EARLY_NUMERIC: tuple[str, ...] = (
    "my_lane_support_balance_15_pct",
    "sup_roam_presence_15_pct",
    "jg_lane_pressure_15_pct",
    "ally_jg_my_lane_presence_15_pct",
    "enemy_jg_my_lane_presence_15_pct",
    "ally_sup_my_lane_presence_15_pct",
    "enemy_sup_my_lane_presence_15_pct",
    "lane_minions_first_10m",
    "jungle_cs_first_10m",
    "max_cs_adv_lane_opp",
    "effective_heal_and_shielding",
    "save_ally_from_death",
    "control_ward_river_enemy_half_pct",
    "dodge_skillshots_small_window",
    "land_skillshots_early",
    "hoarding_1400g_minutes_pct",
    "dead_time_pct",
    "first_dragon_presence",
    "first_voidgrubs_presence",
)

CLEAN_INDIVIDUAL_NUMERIC: tuple[str, ...] = (
    # Efficiency and pace (per-minute / ratios)
    "cspm",
    "dpm",
    "turret_dpm",
    "dgr",
    "vision_per_m",
    "wards_placed_per_m",
    "wards_cleared_per_m",
    "control_wards_per_m",
    "cc_per_m",
    "mitigated_per_m",
    "kill_participation_pct",
    # Discipline and errors (duration-normalised)
    "deaths_per_30m",
    "deaths_before_obj_per_30m",
    "isolated_deaths_per_30m",
    "solo_deaths_per_30m",
    "never_died",
    "first_death_sec_filled",
    "gold_unspent_at_death_avg",
    "bounties_given",
    "bounties_collected",
    "team_bounties_presence_pct",
    "deaths_by_enemy_jungler_at_15",
    # Early individual laning (0-15m)
    "gold_diff_at_15",
    "cs_diff_at_15",
    "level_diff_at_15",
    "kills_at_15",
    "deaths_at_15",
    "assists_at_15",
    "opp_kills_on_me_at_15",
    "opp_kills_on_teammates_at_15",
    "level_6_seconds",
    "item_1_time_diff_vs_opp_sec",
    "plates_diff",
    # Stage 2.5 early lane / process / tick features
    *STAGE25_EARLY_NUMERIC,
)

CLEAN_INDIVIDUAL_EARLY_NUMERIC: tuple[str, ...] = tuple(
    c for c in CLEAN_INDIVIDUAL_NUMERIC if c not in EARLY_CLEAN_EXCLUDE
)
CLEAN_INDIVIDUAL_CATEGORICAL: tuple[str, ...] = ("position",)
CLEAN_INDIVIDUAL_FEATURES: tuple[str, ...] = (
    *CLEAN_INDIVIDUAL_NUMERIC,
    *CLEAN_INDIVIDUAL_CATEGORICAL,
)
CLEAN_INDIVIDUAL_EARLY_FEATURES: tuple[str, ...] = (
    *CLEAN_INDIVIDUAL_EARLY_NUMERIC,
    *CLEAN_INDIVIDUAL_CATEGORICAL,
)
# Stage 3 macro / process candidates ("15+" behavioral aggregates).
# They are OPTIONAL: every Stage 3 feature builder checks dynamically whether
# a column is present in ``player_match.parquet`` and silently skips missing
# ones (safe fallback for older snapshots).  All of them are per-player
# individual/process metrics, never team sums or end-of-game outcome proxies.
STAGE3_MACRO_CANDIDATES: tuple[str, ...] = (
    "mid_lane_15m_plus_pct",
    "side_lane_15m_plus_pct",
    "core_teamfights_presence_pct",
    "core_teamfights_count",
    "overextend_fights_skipped_count",
    "deep_overextend_fights_count",
    "objective_setup_rate_pct",
    "objective_setup_total_count",
    "sup_mid_top_presence_15_pct",
    "enemy_jg_monsters_stolen",
    "scuttle_crab_kills",
    "max_lvl_lead_lane_opp",
    "early_laning_adv",
    "laning_adv",
    "immobilize_and_kill_with_ally",
    "vision_score_adv_lane_opp",
    "outnumbered_kills",
    "kills_on_laners_early_jg",
    "kills_on_other_lanes_early",
    "epic_monster_steals",
    "dead_time_seconds",
    "opp_cs_during_my_deaths",
    "opp_gold_during_my_deaths",
    "recalls_estimated_count",
    "enemy_half_presence_after_15_pct",
    "avg_dist_to_nearest_ally_after_15",
)


def available_stage3_macro_features(df: pd.DataFrame | None) -> tuple[str, ...]:
    """Return Stage 3 macro columns that actually exist (and are numeric).

    Dynamic presence check: any subset (including none) is valid and callers
    must work with whatever is returned.  This is the single source of truth
    for optional new macro columns across graph / skill / Student models.
    """
    if df is None or not hasattr(df, "columns"):
        return ()
    present: list[str] = []
    for col in STAGE3_MACRO_CANDIDATES:
        if col not in df.columns:
            continue
        try:
            values = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            continue
        if values.notna().any():
            present.append(col)
    return tuple(present)


def stage3_macro_feature_names(df: pd.DataFrame | None) -> tuple[str, ...]:
    """Available macro raw columns + their train-fitted role Z-score twins."""
    raw = available_stage3_macro_features(df)
    names: list[str] = list(raw)
    if df is not None and hasattr(df, "columns"):
        for col in raw:
            z = f"{col}_role_z"
            if z in df.columns:
                names.append(z)
    return tuple(names)


# Friendly aliases for the early-clean regime.
EARLY_CLEAN_NUMERIC = CLEAN_INDIVIDUAL_EARLY_NUMERIC
EARLY_CLEAN_FEATURES = CLEAN_INDIVIDUAL_EARLY_FEATURES

# Execution-skill head: absolute execution metrics only (never tier labels,
# team totals or outcome proxies).  position is the only categorical feature.
SKILL_HEAD_NUMERIC: tuple[str, ...] = (
    "cspm",
    "vision_per_m",
    "wards_placed_per_m",
    "wards_cleared_per_m",
    "control_wards_per_m",
    "level_6_seconds",
    "first_death_sec_filled",
    "never_died",
    "deaths_per_30m",
    "isolated_deaths_per_30m",
    "gold_unspent_at_death_avg",
    "dpm",
    "dgr",
    "lane_minions_first_10m",
    "jungle_cs_first_10m",
    "max_cs_adv_lane_opp",
    "effective_heal_and_shielding",
    "save_ally_from_death",
    "control_ward_river_enemy_half_pct",
    "dodge_skillshots_small_window",
    "land_skillshots_early",
    "hoarding_1400g_minutes_pct",
    "dead_time_pct",
    "first_dragon_presence",
    "first_voidgrubs_presence",
    "sup_roam_presence_15_pct",
    "jg_lane_pressure_15_pct",
)
SKILL_HEAD_CATEGORICAL: tuple[str, ...] = ("position",)
SKILL_HEAD_FEATURES: tuple[str, ...] = (
    *SKILL_HEAD_NUMERIC,
    *SKILL_HEAD_CATEGORICAL,
)

# Stage 2.6 Skill Head: Stage 2.5 execution features + strictly pre-15m
# timeline pace/hoarding/roam features + role-centred (train-fitted) Z-scores
# of key execution metrics so role offsets are not mistaken for skill.
STAGE26_TIMELINE_NUMERIC: tuple[str, ...] = TIMELINE_EARLY_FEATURES
STAGE26_ROLE_Z_BASE: tuple[str, ...] = ROLE_Z_BASE_COLUMNS
STAGE26_ROLE_Z_NUMERIC: tuple[str, ...] = ROLE_Z_FEATURES
STAGE26_SKILL_HEAD_NUMERIC: tuple[str, ...] = (
    *SKILL_HEAD_NUMERIC,
    *STAGE26_TIMELINE_NUMERIC,
    *STAGE26_ROLE_Z_NUMERIC,
)
STAGE26_SKILL_HEAD_FEATURES: tuple[str, ...] = (
    *STAGE26_SKILL_HEAD_NUMERIC,
    *SKILL_HEAD_CATEGORICAL,
)


def is_team_or_outcome_proxy(column: Any) -> bool:
    """True when *column* is excluded from the Stage 2 clean feature set."""
    name = str(column).strip().lower()
    if name in TEAM_AND_OUTCOME_PROXIES:
        return True
    return any(pattern.search(name) for pattern in TEAM_AND_OUTCOME_PROXY_REGEXES)


def find_team_or_outcome_proxies(columns: Iterable[Any]) -> list[str]:
    """Return all Stage 2 forbidden proxy columns in *columns*."""
    seen: set[str] = set()
    found: list[str] = []
    for column in columns:
        name = str(column)
        if name not in seen and is_team_or_outcome_proxy(name):
            seen.add(name)
            found.append(name)
    return found


def assert_no_team_or_outcome_proxies(columns: Iterable[Any]) -> None:
    """Raise :class:`LeakageError` if a team/outcome proxy is requested."""
    found = find_team_or_outcome_proxies(columns)
    if found:
        raise LeakageError(
            "Team/outcome proxy or meta-leak columns cannot be used in clean_individual "
            "features: " + ", ".join(found)
        )


def _clean_numeric_column(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").astype("float64")
    return pd.Series(np.nan, index=df.index, dtype="float64")


def _safe_duration_minutes(df: pd.DataFrame) -> pd.Series:
    duration = _clean_numeric_column(df, "duration_seconds")
    return (duration.where(duration > 0) / 60.0).astype("float64")


def add_clean_individual_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with deterministic Stage 2 ``clean_individual`` features.

    Every derived feature is computed strictly from existing ``player_match``
    columns.  Raw end-of-game totals and team aggregates are only used as
    *inputs to normalisation/ratios* and are never returned as model features.
    ``tier_label`` / ``tier_numeric`` are copied through untouched only so that
    downstream evaluation/skill-head targets can still read them; they are
    never part of the clean feature list.
    """
    out = df.copy()
    dur_s = _clean_numeric_column(out, "duration_seconds")
    dur_m = _safe_duration_minutes(out)

    def per_min(total: pd.Series) -> pd.Series:
        return (total / dur_m).astype("float64")

    def per_30m(total: pd.Series) -> pd.Series:
        return (total / dur_m * 30.0).astype("float64")

    cs = _clean_numeric_column(out, "cs")
    cspm_raw = _clean_numeric_column(out, "cspm")
    cspm_derived = per_min(cs)
    cspm = cspm_derived.where(cspm_derived.notna(), cspm_raw)

    damage_to_champions = _clean_numeric_column(out, "damage_to_champions")
    damage_to_turrets = _clean_numeric_column(out, "damage_to_turrets")
    team_damage_pct = _clean_numeric_column(out, "team_damage_pct")
    team_gold_pct = _clean_numeric_column(out, "team_gold_pct")
    dgr_denominator = team_gold_pct.mask(team_gold_pct < 1.0, 1.0)
    dgr = (team_damage_pct / dgr_denominator).astype("float64")

    deaths = _clean_numeric_column(out, "deaths")
    kill_participation_pct = _clean_numeric_column(out, "kill_participation_pct")

    if "first_death_seconds" in out.columns:
        first_death = _clean_numeric_column(out, "first_death_seconds")
        never_died = first_death.isna().astype("float64")
    else:
        first_death = pd.Series(np.nan, index=out.index, dtype="float64")
        never_died = (deaths == 0).astype("float64") if "deaths" in out.columns else pd.Series(
            np.nan, index=out.index, dtype="float64"
        )
    first_death_sec_filled = first_death.fillna(dur_s)

    gold_unspent = _clean_numeric_column(out, "gold_unspent_at_death_avg")
    if "deaths" in out.columns:
        gold_unspent = gold_unspent.where(deaths != 0, 0.0)
    # If deaths == 0 and the source column is missing, still record 0.
    gold_unspent = gold_unspent.mask((deaths == 0) & gold_unspent.isna(), 0.0)

    presence = _clean_numeric_column(out, "team_bounties_presence_pct")
    # Stage 2.5 leak fix: neutral 50.0 imputation instead of a missing-indicator
    # / has_team_bounties flag (which encoded winning/losing team state).
    presence_filled = presence.fillna(50.0)
    team_bounties_present_raw = presence.notna().astype("float64")

    plates_diff = (
        _clean_numeric_column(out, "turret_plates_taken")
        - _clean_numeric_column(out, "opp_turret_plates_taken")
    ).astype("float64")

    # --- Role masks for the Stage 2.5 early lane / process features --------
    if "position" in out.columns:
        pos_raw = out["position"]
    elif "role" in out.columns:
        pos_raw = out["role"]
    else:
        pos_raw = pd.Series("__MISSING__", index=out.index, dtype="object")
    pos_upper = (
        pd.Series(pos_raw, index=out.index)
        .astype("string")
        .str.strip()
        .str.upper()
        .fillna("__MISSING__")
    )
    is_liner = pos_upper.isin(["TOP", "MID", "BOTTOM"])
    is_jungle = pos_upper.eq("JUNGLE")
    is_support = pos_upper.eq("SUPPORT")

    def _role_scoped(column: str, mask: pd.Series) -> pd.Series:
        raw = _clean_numeric_column(out, column)
        return raw.where(mask, 0.0).fillna(0.0).astype("float64")

    def _binary_float(column: str) -> pd.Series:
        if column not in out.columns:
            return pd.Series(np.nan, index=out.index, dtype="float64")
        series = out[column]
        if pd.api.types.is_bool_dtype(series):
            return series.astype("float64")
        non_null = series.dropna()
        if len(non_null) and non_null.map(
            lambda v: isinstance(v, (bool, np.bool_))
        ).all():
            return series.map(
                {True: 1.0, False: 0.0}
            ).astype("float64")
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().any():
            return numeric.astype("float64")
        text = series.astype("string").str.strip().str.lower()
        return text.map(
            {"true": 1.0, "1": 1.0, "yes": 1.0, "false": 0.0, "0": 0.0, "no": 0.0}
        ).astype("float64")

    # Keep raw totals for per-minute / per-30m normalisation so the transform
    # is idempotent if add_clean_individual_features is called twice.
    if "_raw_effective_heal_and_shielding" in out.columns:
        raw_heal = _clean_numeric_column(out, "_raw_effective_heal_and_shielding")
    else:
        raw_heal = _clean_numeric_column(out, "effective_heal_and_shielding")
        out["_raw_effective_heal_and_shielding"] = raw_heal
    if "_raw_save_ally_from_death" in out.columns:
        raw_save = _clean_numeric_column(out, "_raw_save_ally_from_death")
    else:
        raw_save = _clean_numeric_column(out, "save_ally_from_death")
        out["_raw_save_ally_from_death"] = raw_save

    my_lane_support_balance = _role_scoped(
        "my_lane_support_balance_15_pct", is_liner
    )
    ally_jg_lane = _role_scoped("ally_jg_my_lane_presence_15_pct", is_liner)
    enemy_jg_lane = _role_scoped("enemy_jg_my_lane_presence_15_pct", is_liner)
    ally_sup_lane = _role_scoped("ally_sup_my_lane_presence_15_pct", is_liner)
    enemy_sup_lane = _role_scoped("enemy_sup_my_lane_presence_15_pct", is_liner)
    sup_roam = _role_scoped("sup_roam_presence_15_pct", is_support)
    jg_pressure = _role_scoped("jg_lane_pressure_15_pct", is_jungle)

    derived = {
        "cspm": cspm,
        "dpm": per_min(damage_to_champions),
        "turret_dpm": per_min(damage_to_turrets),
        "dgr": dgr,
        "vision_per_m": per_min(_clean_numeric_column(out, "vision_score")),
        "wards_placed_per_m": per_min(_clean_numeric_column(out, "wards_placed")),
        "wards_cleared_per_m": per_min(_clean_numeric_column(out, "wards_cleared")),
        "control_wards_per_m": per_min(_clean_numeric_column(out, "control_wards_bought")),
        "cc_per_m": per_min(_clean_numeric_column(out, "time_ccing_others")),
        "mitigated_per_m": per_min(_clean_numeric_column(out, "damage_self_mitigated")),
        "kill_participation_pct": kill_participation_pct,
        "deaths_per_30m": per_30m(deaths),
        "deaths_before_obj_per_30m": per_30m(
            _clean_numeric_column(out, "deaths_before_objective_60s")
        ),
        "isolated_deaths_per_30m": per_30m(_clean_numeric_column(out, "isolated_deaths")),
        "solo_deaths_per_30m": per_30m(_clean_numeric_column(out, "solo_deaths")),
        "never_died": never_died,
        "first_death_sec_filled": first_death_sec_filled,
        "gold_unspent_at_death_avg": gold_unspent,
        "bounties_given": _clean_numeric_column(out, "bounties_given"),
        "bounties_collected": _clean_numeric_column(out, "bounties_collected"),
        "team_bounties_presence_pct": presence_filled,
        "_team_bounties_present": team_bounties_present_raw,
        "deaths_by_enemy_jungler_at_15": _clean_numeric_column(
            out, "deaths_by_enemy_jungler_at_15"
        ),
        "gold_diff_at_15": _clean_numeric_column(out, "gold_diff_at_15"),
        "cs_diff_at_15": _clean_numeric_column(out, "cs_diff_at_15"),
        "level_diff_at_15": _clean_numeric_column(out, "level_diff_at_15"),
        "kills_at_15": _clean_numeric_column(out, "kills_at_15"),
        "deaths_at_15": _clean_numeric_column(out, "deaths_at_15"),
        "assists_at_15": _clean_numeric_column(out, "assists_at_15"),
        "opp_kills_on_me_at_15": _clean_numeric_column(out, "opp_kills_on_me_at_15"),
        "opp_kills_on_teammates_at_15": _clean_numeric_column(
            out, "opp_kills_on_teammates_at_15"
        ),
        "level_6_seconds": _clean_numeric_column(out, "level_6_seconds"),
        "item_1_time_diff_vs_opp_sec": _clean_numeric_column(
            out, "item_1_time_diff_vs_opp_sec"
        ),
        "plates_diff": plates_diff,
        # Stage 2.5 early lane / process / tick features.
        "my_lane_support_balance_15_pct": my_lane_support_balance,
        "sup_roam_presence_15_pct": sup_roam,
        "jg_lane_pressure_15_pct": jg_pressure,
        "ally_jg_my_lane_presence_15_pct": ally_jg_lane,
        "enemy_jg_my_lane_presence_15_pct": enemy_jg_lane,
        "ally_sup_my_lane_presence_15_pct": ally_sup_lane,
        "enemy_sup_my_lane_presence_15_pct": enemy_sup_lane,
        "lane_minions_first_10m": _clean_numeric_column(
            out, "lane_minions_first_10m"
        ),
        "jungle_cs_first_10m": _clean_numeric_column(out, "jungle_cs_first_10m"),
        "max_cs_adv_lane_opp": _clean_numeric_column(out, "max_cs_adv_lane_opp"),
        "effective_heal_and_shielding": per_min(raw_heal),
        "save_ally_from_death": per_30m(raw_save),
        "control_ward_river_enemy_half_pct": _clean_numeric_column(
            out, "control_ward_river_enemy_half_pct"
        ),
        "dodge_skillshots_small_window": _clean_numeric_column(
            out, "dodge_skillshots_small_window"
        ),
        "land_skillshots_early": _clean_numeric_column(
            out, "land_skillshots_early"
        ),
        "hoarding_1400g_minutes_pct": _clean_numeric_column(
            out, "hoarding_1400g_minutes_pct"
        ),
        "dead_time_pct": _clean_numeric_column(out, "dead_time_pct"),
        "first_dragon_presence": _binary_float("first_dragon_presence"),
        "first_voidgrubs_presence": _binary_float("first_voidgrubs_presence"),
    }
    for name, values in derived.items():
        out[name] = values

    if "position" in out.columns:
        position = out["position"]
    elif "role" in out.columns:
        position = out["role"]
    else:
        position = pd.Series("__missing__", index=out.index, dtype="object")
    out["position"] = (
        position.astype("string").str.strip().str.upper().fillna("__missing__").astype(str)
    )
    return out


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
    feature_mode: str = "auto",
    include_champion: bool = False,
) -> list[str]:
    """Choose model features while enforcing the anti-leakage policy.

    ``feature_mode="auto"`` preserves the Stage 1 behaviour: if *feature_cols*
    is ``None`` all numeric/bool columns plus declared categorical columns are
    selected (minus legacy leaky columns).

    ``feature_mode="clean_individual"`` returns only the deterministic clean
    individual feature set from :data:`CLEAN_INDIVIDUAL_FEATURES` (derived by
    :func:`add_clean_individual_features`).  All team/outcome proxies,
    end-of-game raw totals, meta-leaks and tier columns are strictly forbidden.

    ``feature_mode="clean_individual_early"`` is the Stage 2.5 early-clean
    regime: same policy minus late/result proxies ``turret_dpm`` and
    ``bounties_*`` (see :data:`EARLY_CLEAN_EXCLUDE`).
    """
    mode = str(feature_mode or "auto").strip().lower()
    early_clean = mode in {"clean_individual_early", "early_clean", "clean_early"}
    if mode not in {
        "auto",
        "clean_individual",
        "clean_individual_early",
        "early_clean",
        "clean_early",
    }:
        raise ValueError(
            f"Unknown feature_mode '{feature_mode}'. Expected 'auto', "
            "'clean_individual' or 'clean_individual_early'."
        )
    exclude = set(extra_exclude or ()) | {target_col}

    if mode in {"clean_individual", "clean_individual_early", "early_clean", "clean_early"}:
        enriched = add_clean_individual_features(df)
        if feature_cols is not None:
            requested = list(feature_cols)
            assert_no_leaky_columns(requested)
            assert_no_team_or_outcome_proxies(requested)
            if early_clean:
                late_requested = [c for c in requested if c in EARLY_CLEAN_EXCLUDE]
                if late_requested:
                    raise LeakageError(
                        "Late/result-proxy features are forbidden in early clean "
                        "regime: " + ", ".join(late_requested)
                    )
            cols: list[str] = []
            for column in requested:
                if column not in enriched.columns:
                    raise KeyError(f"Feature column '{column}' not found in DataFrame")
                if column not in cols:
                    cols.append(column)
        else:
            base_numeric = (
                CLEAN_INDIVIDUAL_EARLY_NUMERIC
                if early_clean
                else CLEAN_INDIVIDUAL_NUMERIC
            )
            cols = [c for c in base_numeric if c not in exclude]
            if "position" not in exclude:
                cols.append("position")
            if (
                include_champion
                and "champion" in enriched.columns
                and "champion" not in exclude
            ):
                cols.append("champion")
        assert_no_leaky_columns(cols)
        assert_no_team_or_outcome_proxies(cols)
        forbidden_exclusions = [c for c in cols if c in exclude]
        if forbidden_exclusions:
            raise LeakageError(
                "Excluded/target columns cannot be used as features: "
                + ", ".join(forbidden_exclusions)
            )
        if not cols:
            raise ValueError("No usable clean_individual feature columns found.")
        return cols

    cats = _existing_categoricals(df, categorical_features)
    if feature_cols is not None:
        requested = list(feature_cols)
        # Report forbidden columns (even if absent) before missing-column errors.
        assert_no_leaky_columns(requested)
        cols = []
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
