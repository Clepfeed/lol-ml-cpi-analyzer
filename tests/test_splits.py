"""Unit tests for strict match-level splits and stability cohort helper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.splits import (
    GroupSplit,
    MissingCohortError,
    assert_group_disjoint,
    make_group_kfold,
    make_group_splits,
    make_stability_eval,
)


def _match_sets(df: pd.DataFrame, idx: np.ndarray, col: str = "match_id") -> set:
    return set(df.iloc[idx][col].tolist())


def test_holdout_groups_disjoint_complete_and_sized(demo_df):
    split = make_group_splits(
        demo_df, test_size=0.2, val_size=0.25, seed=42, rank_col="player_rank"
    )
    info = assert_group_disjoint(split, demo_df)
    assert info["n_train_rows"] + info["n_val_rows"] + info["n_test_rows"] == len(demo_df)

    # No match_id leaks between any pair of splits.
    train_m = _match_sets(demo_df, split.train_idx)
    val_m = _match_sets(demo_df, split.val_idx)
    test_m = _match_sets(demo_df, split.test_idx)
    assert train_m.isdisjoint(val_m)
    assert train_m.isdisjoint(test_m)
    assert val_m.isdisjoint(test_m)
    assert len(train_m) + len(val_m) + len(test_m) == demo_df["match_id"].nunique()

    # No row is assigned twice.
    all_idx = np.concatenate([split.train_idx, split.val_idx, split.test_idx])
    assert len(all_idx) == len(np.unique(all_idx)) == len(demo_df)

    # Proportions: test ~20% of matches, val ~25% of remaining dev matches.
    n_groups = demo_df["match_id"].nunique()
    assert abs(len(test_m) / n_groups - 0.2) < 0.06
    assert abs(len(val_m) / (len(train_m) + len(val_m)) - 0.25) < 0.08
    assert split.meta["method"] in {"stratified_group_kfold", "group_shuffle_split"}
    summary = split.summary()
    assert summary["n_train"] == len(split.train_idx)


def test_holdout_is_deterministic_for_same_seed(demo_df):
    a = make_group_splits(demo_df, seed=7)
    b = make_group_splits(demo_df, seed=7)
    c = make_group_splits(demo_df, seed=8)
    for name in ("train_idx", "val_idx", "test_idx"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    assert not (
        np.array_equal(a.test_idx, c.test_idx) and np.array_equal(a.train_idx, c.train_idx)
    )


def test_holdout_keeps_whole_matches_together(demo_df):
    split = make_group_splits(demo_df, seed=11)
    for idx in (split.train_idx, split.val_idx, split.test_idx):
        sizes = demo_df.iloc[idx].groupby("match_id").size()
        assert (sizes == 10).all(), "Every match must stay intact inside one split"


def test_holdout_without_target_uses_rank_stratification(demo_df):
    df = demo_df.drop(columns=["win"])
    split = make_group_splits(df, target_col=None, seed=3, rank_col="player_rank")
    assert_group_disjoint(split, df)
    assert len(split.test_idx) > 0 and len(split.val_idx) > 0 and len(split.train_idx) > 0


def test_assert_group_disjoint_detects_leakage(demo_df):
    split = make_group_splits(demo_df, seed=5)
    leaking_test = np.concatenate([split.test_idx[:-1], split.train_idx[:1]])
    bad = GroupSplit(split.train_idx, split.val_idx, leaking_test)
    with pytest.raises(AssertionError, match="leak"):
        assert_group_disjoint(bad, demo_df)

    with pytest.raises(AssertionError, match="empty"):
        assert_group_disjoint(
            GroupSplit(split.train_idx, split.val_idx, np.array([], dtype=int)), demo_df
        )

    incomplete = GroupSplit(split.train_idx[:-10], split.val_idx, split.test_idx)
    with pytest.raises(AssertionError, match="not covered"):
        assert_group_disjoint(incomplete, demo_df)


def test_invalid_split_parameters(demo_df):
    with pytest.raises(ValueError):
        make_group_splits(demo_df, test_size=0.0)
    with pytest.raises(ValueError):
        make_group_splits(demo_df, test_size=1.0)
    with pytest.raises(ValueError):
        make_group_splits(demo_df, val_size=0.0)
    with pytest.raises(KeyError):
        make_group_splits(demo_df, group_col="does_not_exist")
    tiny = demo_df[demo_df["match_id"].isin(demo_df["match_id"].unique()[:3])]
    with pytest.raises(ValueError):
        make_group_splits(tiny)
    bad = demo_df.copy()
    bad.loc[0, "match_id"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        make_group_splits(bad)


def test_group_kfold_disjoint_and_covers_every_match(demo_df):
    folds = make_group_kfold(demo_df, n_splits=5, seed=13)
    assert len(folds) == 5
    all_groups = set(demo_df["match_id"].unique())
    val_groups_union: set = set()
    for train_idx, val_idx in folds:
        train_m = _match_sets(demo_df, train_idx)
        val_m = _match_sets(demo_df, val_idx)
        assert train_m.isdisjoint(val_m)
        assert len(np.union1d(train_idx, val_idx)) == len(demo_df)
        assert val_groups_union.isdisjoint(val_m)
        val_groups_union |= val_m
    assert val_groups_union == all_groups


def _stability_frame() -> pd.DataFrame:
    rows = []
    specs = {
        "player_A": ("stability", 25),
        "player_B": ("stability", 24),   # below min_matches -> excluded
        "player_C": ("general", 30),     # wrong cohort -> excluded
        "player_D": ("stability", 26),
    }
    base_time = 1_700_000_000
    for player, (cohort, count) in specs.items():
        for i in range(count):
            rows.append(
                {
                    "match_id": f"{player}_m{i:03d}",
                    "player_id": player,
                    "game_start_timestamp": base_time + i * 3600,
                    "cohort": cohort,
                }
            )
    frame = pd.DataFrame(rows)
    # Shuffle rows so ordering must rely on timestamps, not input order.
    return frame.sample(frac=1.0, random_state=5).reset_index(drop=True)


def test_stability_eval_selection_counts_and_chronological_parity():
    df = _stability_frame()
    split = make_stability_eval(df, min_matches=25)
    assert split.player_ids == ["player_A", "player_D"]
    assert len(split.rows) == 25 + 26
    assert split.summary()["n_players"] == 2
    assert split.summary()["n_even"] == 13 + 13
    assert split.summary()["n_odd"] == 12 + 13
    assert split.player_game_counts.to_dict() == {"player_A": 25, "player_D": 26}

    # Every row_index must map back to the same player/match in the source df.
    for _, row in split.rows.iterrows():
        src = df.loc[int(row["row_index"])]
        assert src["player_id"] == row["player_id"]
        assert src["match_id"] == row["match_id"]

    for player in ("player_A", "player_D"):
        part = split.rows[split.rows["player_id"] == player].sort_values("game_order")
        assert part["game_order"].tolist() == list(range(len(part)))
        # chronological order
        assert part["match_time"].is_monotonic_increasing
        # even = 0-based even positions, odd = 1-based odd positions
        expected = ["even" if i % 2 == 0 else "odd" for i in range(len(part))]
        assert part["parity"].tolist() == expected

    # even_index + odd_index partition the stability rows exactly
    even_idx = set(split.even_index.tolist())
    odd_idx = set(split.odd_index.tolist())
    assert even_idx.isdisjoint(odd_idx)
    assert even_idx | odd_idx == set(split.rows["row_index"].tolist())


def test_stability_eval_boolean_cohort_and_missing_cohort():
    base = _stability_frame()
    bool_df = base[base["player_id"].isin(["player_A", "player_D"])].copy()
    bool_df["stability_cohort"] = bool_df["player_id"] == "player_A"
    # player_A has 25 True rows, player_D 26 False rows -> only player_A selected
    split = make_stability_eval(bool_df, min_matches=25, cohort_col="stability_cohort")
    assert split.player_ids == ["player_A"]
    assert len(split.rows) == 25

    numeric_df = bool_df.drop(columns=["cohort", "stability_cohort"]).copy()
    numeric_df["is_stability_cohort"] = bool_df["stability_cohort"].astype(int).to_numpy()
    split_num = make_stability_eval(numeric_df, min_matches=25)
    assert split_num.player_ids == ["player_A"]

    no_cohort = bool_df.drop(columns=["cohort", "stability_cohort"])
    with pytest.raises(MissingCohortError):
        make_stability_eval(no_cohort, min_matches=25)
    empty = make_stability_eval(no_cohort, min_matches=25, allow_missing_cohort=True)
    assert empty.rows.empty and empty.player_ids == []


def test_stability_eval_empty_when_nobody_qualifies():
    df = _stability_frame()
    split = make_stability_eval(df, min_matches=100)
    assert split.rows.empty
    assert split.player_ids == []
    assert split.even_index.size == 0 and split.odd_index.size == 0


def _pinned_fixture_frame():
    rows = []
    base_ts = 1_700_000_000
    # 2,200 stratified matches (enough for 1000 test + 500 val + train).
    for i in range(2200):
        match_id = f"STRAT_{i:05d}"
        tier = i % 10 + 1
        for slot in range(10):
            rows.append(
                {
                    "match_id": match_id,
                    "player_id": f"reg_{i}_{slot}",
                    "team_id": 100 if slot < 5 else 200,
                    "position": ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"][slot % 5],
                    "win": int(slot % 2 == 0),
                    "player_rank": tier,
                    "tier_label": f"TIER_{tier}",
                    "cohort": "stratified",
                    "game_start_timestamp": base_ts + i * 60,
                }
            )
    # 600 stability matches from 15 core players (>=20 games each).
    for i in range(600):
        match_id = f"STAB_{i:05d}"
        tier = i % 10 + 1
        core = f"stab_core_{i % 15:02d}"
        for slot in range(10):
            player = core if slot == 0 else f"stab_fill_{i}_{slot}"
            rows.append(
                {
                    "match_id": match_id,
                    "player_id": player,
                    "team_id": 100 if slot < 5 else 200,
                    "position": ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"][slot % 5],
                    "win": int(slot % 2 == 0),
                    "player_rank": tier,
                    "tier_label": f"TIER_{tier}",
                    "cohort": "stability",
                    "game_start_timestamp": base_ts + 1_000_000 + i * 60,
                }
            )
    # 30 extra stability matches with only low-frequency (<20 games) players.
    for i in range(30):
        match_id = f"STAB_LOW_{i:03d}"
        for slot in range(10):
            rows.append(
                {
                    "match_id": match_id,
                    "player_id": f"lowfreq_{i}_{slot}",
                    "team_id": 100 if slot < 5 else 200,
                    "position": ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"][slot % 5],
                    "win": int(slot % 2 == 0),
                    "player_rank": 4,
                    "tier_label": "TIER_4",
                    "cohort": "stability",
                    "game_start_timestamp": base_ts + 2_000_000 + i * 60,
                }
            )
    return pd.DataFrame(rows)


def test_pinned_split_isolates_entire_stability_cohort_from_train(tmp_path):
    from src.splits import (
        assert_pinned_disjoint,
        load_pinned_eval_ids,
        make_pinned_splits,
    )

    df = _pinned_fixture_frame()
    pinned_path = tmp_path / "pinned_eval_ids.json"
    split = make_pinned_splits(df, pinned_path=pinned_path, seed=42)
    info = assert_pinned_disjoint(split, df)
    # 600 eligible stability matches are pinned; the 30 low-frequency matches
    # are held out via excluded_stability_idx, never in train.
    assert split.meta["n_stability_matches"] == 600
    assert split.meta["n_excluded_stability_matches"] == 30
    assert info["n_stability_groups"] == 600
    assert info["n_excluded_stability_groups"] == 30
    train_df = df.iloc[split.train_idx]
    assert train_df["match_id"].nunique() == 700
    assert (train_df["cohort"].str.lower() == "stratified").all()
    assert set(train_df["cohort"].str.lower()) == {"stratified"}
    assert set(df.iloc[split.train_idx]["match_id"]).isdisjoint(
        set(df.loc[df["cohort"] == "stability", "match_id"])
    )
    # Low-frequency stability matches are not part of pinned stability exam.
    payload = load_pinned_eval_ids(pinned_path)
    assert len(payload["stability_match_ids"]) == 600
    assert set(df.iloc[split.excluded_stability_idx]["match_id"]) == {
        f"STAB_LOW_{i:03d}" for i in range(30)
    }


def test_refresh_stability_pin_updates_only_stability_block(tmp_path):
    from src.splits import (
        assert_pinned_disjoint,
        load_pinned_eval_ids,
        make_pinned_splits,
        save_pinned_eval_ids,
    )

    df = _pinned_fixture_frame()
    pinned_path = tmp_path / "pinned_eval_ids.json"
    first = make_pinned_splits(df, pinned_path=pinned_path, seed=42)
    initial = load_pinned_eval_ids(pinned_path)
    frozen_test = list(initial["test_match_ids"])
    frozen_val = list(initial["val_match_ids"])

    # Simulate an old snapshot where only a subset of stability matches was pinned.
    stale = dict(initial)
    stale["stability_match_ids"] = list(initial["stability_match_ids"][:100])
    save_pinned_eval_ids(stale, pinned_path)
    refreshed = make_pinned_splits(
        df, pinned_path=pinned_path, seed=42, refresh_stability_pin=True
    )
    payload = load_pinned_eval_ids(pinned_path)
    assert payload["test_match_ids"] == frozen_test
    assert payload["val_match_ids"] == frozen_val
    assert len(payload["stability_match_ids"]) == 600
    assert payload["stability_refreshed_at"]
    assert refreshed.meta["stability_refreshed_now"] is True
    assert_pinned_disjoint(refreshed, df)
    train_matches = set(df.iloc[refreshed.train_idx]["match_id"])
    assert train_matches.isdisjoint(set(payload["stability_match_ids"]))
    assert train_matches.isdisjoint(
        set(df.loc[df["cohort"] == "stability", "match_id"])
    )


def test_refresh_stability_pin_cli_smoke_on_synthetic_data(tmp_path):
    """CI smoke: `python -m src.splits --refresh-stability-pin` on parquet."""
    from src.splits import (
        load_pinned_eval_ids,
        main as splits_main,
        save_pinned_eval_ids,
    )

    df = _pinned_fixture_frame()
    data_path = tmp_path / "synthetic_player_match.parquet"
    pinned_path = tmp_path / "pinned_eval_ids.json"
    df.to_parquet(data_path, index=False)

    common_args = [
        "--data",
        str(data_path),
        "--pinned-path",
        str(pinned_path),
        "--test-matches",
        "20",
        "--val-matches",
        "10",
        "--min-train-matches",
        "20",
        "--quiet",
    ]
    assert splits_main(common_args) == 0
    initial = load_pinned_eval_ids(pinned_path)
    assert initial is not None
    frozen_test = list(initial["test_match_ids"])
    frozen_val = list(initial["val_match_ids"])
    assert len(initial["stability_match_ids"]) == 600

    stale = dict(initial)
    stale["stability_match_ids"] = list(initial["stability_match_ids"][:50])
    save_pinned_eval_ids(stale, pinned_path)

    assert splits_main(common_args + ["--refresh-stability-pin"]) == 0
    refreshed = load_pinned_eval_ids(pinned_path)
    assert refreshed["test_match_ids"] == frozen_test
    assert refreshed["val_match_ids"] == frozen_val
    assert len(refreshed["stability_match_ids"]) == 600
    assert refreshed.get("stability_refreshed_at")
