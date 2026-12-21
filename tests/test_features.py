"""Unit tests for feature preprocessing and anti-leakage rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import adapt_schema
from src.features import (
    LeakageError,
    assert_no_leaky_columns,
    build_preprocessor,
    extract_feature_importance,
    find_leaky_columns,
    is_leaky_column,
    permutation_feature_importance,
    prepare_feature_frame,
    resolve_player_rank,
    select_feature_columns,
    split_feature_types,
    tier_to_rank,
)


@pytest.mark.parametrize(
    "column",
    [
        "win",
        "is_win",
        "game_result",
        "lp_gain",
        "lp_change",
        "cpi",
        "cpi_laning",
        "cpi_combat",
        "weak_link_pen",
        "teacher_score",
        "win_prob",
        "score",
        "match_id",
        "player_id",
        "team_id",
        "game_start_timestamp",
        "cohort",
        "stability_cohort",
        "player_rank",
        "tier",
        "rank",
        "tier_numeric",
        "tier_label",
        "avg_tier_numeric",
        "seed_tier",
        "seed_puuid",
        "participant_id",
        "champion_id",
        "gold_earned",
        "nexus_destroyed",
        "towers_destroyed",
        "inhibs_team_destroyed",
        "games_played",
        "player_career_games",
        "player_avg_kda",
        "kills_at_31",
        "dragons_team_at_31",
        "target_future_skill",
        "post_match_mvp",
    ],
)
def test_leaky_columns_are_detected(column):
    assert is_leaky_column(column)


@pytest.mark.parametrize(
    "column",
    [
        "kills",
        "deaths",
        "assists",
        "kda",
        "cspm",
        "gpm",
        "gold_diff_at_15",
        "cs_diff_at_15",
        "vision_score",
        "team_damage_pct",
        "first_blood_victim",
        "first_tower_kill",
        "reached_31m",
        "champion",
        "position",
        "duration_seconds",
        "queue_id",
        "winrate_kills",  # not an exact win_rate aggregate
    ],
)
def test_clean_gameplay_columns_are_allowed(column):
    assert not is_leaky_column(column)


def test_find_and_assert_no_leaky_columns():
    cols = ["kills", "win", "cpi_laning", "gold_diff_at_15"]
    assert find_leaky_columns(cols) == ["win", "cpi_laning"]
    assert_no_leaky_columns(["kills", "deaths"])
    with pytest.raises(LeakageError, match="win"):
        assert_no_leaky_columns(cols)


def test_select_feature_columns_auto_excludes_all_leaky_and_metadata(demo_df):
    cols = select_feature_columns(
        demo_df, categorical_features=["position", "champion"]
    )
    assert "position" in cols and "champion" in cols
    assert "kills" in cols and "gold_diff_at_15" in cols and "reached_31m" in cols
    for forbidden in (
        "win",
        "match_id",
        "player_id",
        "team_id",
        "player_rank",
        "tier",
        "cohort",
        "lp_gain",
        "player_career_games",
        "player_avg_kda",
        "game_start_timestamp",
    ):
        assert forbidden not in cols
    assert not any(c.endswith("_at_31") for c in cols)
    assert find_leaky_columns(cols) == []


def test_select_feature_columns_explicit_list_is_validated(demo_df):
    explicit = ["kills", "deaths", "assists", "position"]
    cols = select_feature_columns(demo_df, feature_cols=explicit, categorical_features=["position"])
    assert cols == explicit
    with pytest.raises(LeakageError):
        select_feature_columns(demo_df, feature_cols=["kills", "win"])
    with pytest.raises(LeakageError):
        select_feature_columns(demo_df, feature_cols=["kills", "cpi_combat"])
    with pytest.raises(KeyError):
        select_feature_columns(demo_df, feature_cols=["kills", "no_such_column"])
    # extra_exclude removes columns even if they are otherwise allowed.
    cols = select_feature_columns(
        demo_df, categorical_features=["position"], extra_exclude=["kills"]
    )
    assert "kills" not in cols
    with pytest.raises(LeakageError):
        select_feature_columns(
            demo_df, feature_cols=["kills", "deaths"], extra_exclude=["kills"]
        )


def test_select_feature_columns_excludes_tier_aliases_and_gold_earned(demo_df):
    frame = demo_df.copy()
    frame["tier_numeric"] = frame["player_rank"].astype(int)
    frame["tier_label"] = frame["tier"].astype(str).str.upper()
    frame["seed_tier"] = "DIAMOND"
    frame["participant_id"] = np.tile(np.arange(1, 11), len(frame) // 10)
    frame["champion_id"] = 103
    frame["gold_earned"] = frame["gpm"] * frame["duration_seconds"] / 60.0
    frame["nexus_destroyed"] = 1
    frame["towers_destroyed"] = 5
    cols = select_feature_columns(
        frame, categorical_features=["position", "champion"]
    )
    for forbidden in (
        "tier_numeric",
        "tier_label",
        "seed_tier",
        "participant_id",
        "champion_id",
        "gold_earned",
        "nexus_destroyed",
        "towers_destroyed",
    ):
        assert forbidden not in cols, forbidden
    assert "kills" in cols and "position" in cols and "champion" in cols
    assert find_leaky_columns(cols) == []
    # Explicitly requesting a rank alias / raw gold total must raise LeakageError.
    for forbidden in ("tier_numeric", "tier_label", "gold_earned"):
        with pytest.raises(LeakageError):
            select_feature_columns(frame, feature_cols=["kills", forbidden])


def test_prepare_frame_and_preprocessor_handle_nan_and_unseen_categories(demo_df):
    feature_cols = ["kills", "deaths", "gold_diff_at_15", "position", "champion"]
    numeric, categorical = split_feature_types(demo_df, feature_cols, ["position", "champion"])
    assert numeric == ["kills", "deaths", "gold_diff_at_15"]
    assert categorical == ["position", "champion"]
    X = prepare_feature_frame(demo_df, feature_cols, ["position", "champion"])
    assert X["kills"].dtype == float
    assert X["position"].map(lambda v: isinstance(v, str)).all()
    assert list(X.columns) == feature_cols

    train = X.iloc[:1000].copy()
    train.loc[train.index[:10], "kills"] = np.nan
    test = X.iloc[1000:1100].copy()
    test.loc[test.index[0], "champion"] = "Brand_New_Champion"
    test.loc[test.index[1], "kills"] = np.nan

    prep = build_preprocessor(
        numeric, categorical, scale_numeric=True, one_hot_min_frequency=5
    )
    train_mat = prep.fit_transform(train)
    test_mat = prep.transform(test)
    assert train_mat.shape[0] == len(train) and test_mat.shape[0] == len(test)
    assert np.isfinite(train_mat).all()
    assert np.isfinite(test_mat).all()
    names = prep.get_feature_names_out()
    assert len(names) == train_mat.shape[1]
    assert any("missingindicator" in str(n) for n in names)


def test_preprocessor_requires_at_least_one_feature():
    with pytest.raises(ValueError):
        build_preprocessor([], [])


def test_extract_feature_importance_for_linear_and_tree(demo_df):
    cols = select_feature_columns(demo_df, categorical_features=["position"])
    numeric, categorical = split_feature_types(demo_df, cols, ["position"])
    X = prepare_feature_frame(demo_df, cols, ["position"])
    y = demo_df["win"].astype(int)

    prep = build_preprocessor(numeric, categorical, scale_numeric=True, one_hot_min_frequency=10)
    pipe = Pipeline(
        [("preprocess", prep), ("model", LogisticRegression(max_iter=500, C=0.5))]
    )
    pipe.fit(X.iloc[:1000], y.iloc[:1000])
    fi = extract_feature_importance(pipe, top_n=15)
    assert len(fi) == 15
    assert list(fi.columns) == ["feature", "importance", "signed_importance"]
    assert fi["importance"].is_monotonic_decreasing
    assert (fi["importance"] >= 0).all()
    assert np.isfinite(fi["signed_importance"]).any()
    assert "coefficient" in fi.attrs["importance_label"]
    assert not any(name.startswith(("num__", "cat__")) for name in fi["feature"])

    fi_all = extract_feature_importance(pipe, top_n=None)
    assert len(fi_all) > 15

    # Model-agnostic permutation importance fallback (small sample for speed).
    perm = permutation_feature_importance(
        pipe, X.iloc[1000:1150], y.iloc[1000:1150], n_repeats=2, seed=1, top_n=10
    )
    assert len(perm) == 10
    assert {"feature", "importance", "importance_std"}.issubset(perm.columns)
    assert "permutation" in perm.attrs["importance_label"]


@pytest.mark.parametrize(
    "value,expected",
    [
        ("Iron", 1.0),
        ("Bronze", 2.0),
        ("Silver", 3.0),
        ("Gold", 4.0),
        ("Platinum", 5.0),
        ("plat", 5.0),
        ("Platinum II", 5.0),
        ("Emerald", 6.0),
        ("Diamond", 7.0),
        ("Diamond 1", 7.0),
        ("Master", 8.0),
        ("Grandmaster", 9.0),
        ("Grand Master", 9.0),
        ("GM", 9.0),
        ("Challenger", 10.0),
        ("challenger", 10.0),
        (7, 7.0),
        (7.0, 7.0),
        ("10", 10.0),
    ],
)
def test_tier_to_rank_valid(value, expected):
    assert tier_to_rank(value) == expected


@pytest.mark.parametrize("value", [None, "", "NaN", "unranked", 0, 11, 5.5, "Mythic", True])
def test_tier_to_rank_invalid(value):
    assert np.isnan(tier_to_rank(value))


def test_resolve_player_rank_from_tier_and_numeric(demo_df):
    ranks = resolve_player_rank(demo_df)
    assert ranks.notna().all()
    assert ranks.between(1, 10).all()
    assert (ranks == demo_df["player_rank"]).all()
    from_tier = resolve_player_rank(demo_df, "tier")
    assert (from_tier == demo_df["player_rank"]).all()
    with pytest.raises(KeyError):
        resolve_player_rank(demo_df, "missing_rank_col")


def test_resolve_player_rank_supports_tier_numeric_tier_label_and_nan():
    frame = pd.DataFrame(
        {
            "tier_numeric": pd.Series([1, 7, pd.NA, 10], dtype="Int32"),
            "tier_label": ["IRON", "DIAMOND", "MASTER", "CHALLENGER"],
        }
    )
    ranks = resolve_player_rank(frame)
    assert ranks.iloc[0] == 1.0
    assert ranks.iloc[1] == 7.0
    assert np.isnan(ranks.iloc[2])
    assert ranks.iloc[3] == 10.0
    # Auto-detection without adapt_schema also finds tier_numeric / tier_label.
    only_label = frame.drop(columns=["tier_numeric"])
    assert resolve_player_rank(only_label).tolist() == [1.0, 7.0, 8.0, 10.0]
    only_numeric = frame.drop(columns=["tier_label"])
    assert resolve_player_rank(only_numeric).iloc[0] == 1.0
    assert np.isnan(resolve_player_rank(only_numeric).iloc[2])


def test_adapt_schema_maps_common_real_column_names():
    raw = pd.DataFrame(
        {
            "match_id": [101, 101, 102],
            "puuid": ["u1", "u2", "u1"],
            "team": ["100", "200", "100"],
            "tier": ["Diamond", "Gold", "Diamond"],
            "stability_cohort": [True, False, True],
            "result": ["Win", "Loss", "Win"],
        }
    )
    adapted = adapt_schema(raw)
    assert adapted["match_id"].tolist() == ["101", "101", "102"]
    assert adapted["player_id"].tolist() == ["u1", "u2", "u1"]
    assert adapted["team_id"].tolist() == ["100", "200", "100"]
    assert adapted["player_rank"].tolist() == [7.0, 4.0, 7.0]
    assert adapted["win"].tolist() == [1, 0, 1]
    assert adapted["cohort"].tolist() == ["stability", "general", "stability"]
    # Idempotent on canonical schema
    again = adapt_schema(adapted)
    assert again["win"].tolist() == [1, 0, 1]

    with pytest.raises(ValueError, match="match_id"):
        adapt_schema(pd.DataFrame({"player_id": ["a"], "win": [1]}))


def test_adapt_schema_maps_lol_datataker_extractor_schema():
    raw = pd.DataFrame(
        {
            "match_id": ["EUN1_1", "EUN1_1"],
            "puuid": ["u1", "u2"],
            "participant_id": [1, 2],
            "team_id": [100, 200],
            "side": ["blue", "red"],
            "role": ["mid", "utility"],
            "champion_id": [103, 117],
            "champion_name": ["Ahri", "Lulu"],
            "tier_numeric": pd.Series([7, pd.NA], dtype="Int32"),
            "tier_label": ["DIAMOND", "DIAMOND"],
            "win": [True, False],
            "cohort": ["stability", "stratified"],
            "seed_tier": ["DIAMOND", "DIAMOND"],
            "queue_id": [420, 420],
            "duration_sec": [1900, 1900],
            "reached_31m": [True, True],
            "gold_earned": [15000, 9000],
        }
    )
    adapted = adapt_schema(raw)
    assert adapted["player_id"].tolist() == ["u1", "u2"]
    assert adapted["position"].tolist() == ["MID", "SUPPORT"]
    assert adapted["champion"].tolist() == ["Ahri", "Lulu"]
    assert adapted["duration_seconds"].tolist() == [1900, 1900]
    assert adapted["player_rank"].tolist()[0] == 7.0
    assert adapted["cohort"].tolist() == ["stability", "general"]
    assert adapted["win"].tolist() == [1, 0]
    # fallback to tier_label when tier_numeric is unavailable
    label_only = raw.drop(columns=["tier_numeric"])
    assert adapt_schema(label_only)["player_rank"].tolist() == [7.0, 7.0]
    # reached_31m derived from duration if absent
    no_reached = raw.drop(columns=["reached_31m"]).copy()
    no_reached["duration_sec"] = [1700, 2000]
    assert adapt_schema(no_reached)["reached_31m"].tolist() == [False, True]
    # idempotent
    assert adapt_schema(adapted)["position"].tolist() == ["MID", "SUPPORT"]
