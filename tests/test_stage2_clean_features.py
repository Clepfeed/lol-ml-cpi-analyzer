"""Unit tests for Stage 2 clean_individual features, OOF deconfounding and Double ML."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.deconfound import (
    DEFAULT_DECONFOUNDER_NUMERIC,
    DEFAULT_RESIDUAL_TARGETS,
    OOFResidualizer,
    build_stage2_feature_frame,
    double_ml_robinson,
)
from src.features import (
    CLEAN_INDIVIDUAL_FEATURES,
    CLEAN_INDIVIDUAL_NUMERIC,
    SKILL_HEAD_FEATURES,
    SKILL_HEAD_NUMERIC,
    TEAM_AND_OUTCOME_PROXIES,
    LeakageError,
    add_clean_individual_features,
    assert_no_leaky_columns,
    assert_no_team_or_outcome_proxies,
    find_leaky_columns,
    find_team_or_outcome_proxies,
    prepare_feature_frame,
    select_feature_columns,
)


def _clean_formula_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["m1", "m1"],
            "player_id": ["p1", "p2"],
            "position": ["mid", "support"],
            "duration_seconds": [1800.0, 600.0],
            "cs": [180.0, 20.0],
            "cspm": [10.0, 2.0],
            "damage_to_champions": [30000.0, 6000.0],
            "damage_to_turrets": [6000.0, 600.0],
            "team_damage_pct": [25.0, 10.0],
            "team_gold_pct": [20.0, 25.0],
            "vision_score": [36.0, 20.0],
            "wards_placed": [12.0, 5.0],
            "wards_cleared": [6.0, 1.0],
            "control_wards_bought": [3.0, 4.0],
            "time_ccing_others": [45.0, 20.0],
            "damage_self_mitigated": [18000.0, 4000.0],
            "kill_participation_pct": [60.0, 70.0],
            "deaths": [0.0, 2.0],
            "first_death_seconds": [np.nan, 120.0],
            "deaths_before_objective_60s": [3.0, 1.0],
            "isolated_deaths": [1.0, 2.0],
            "solo_deaths": [2.0, 1.0],
            "gold_unspent_at_death_avg": [np.nan, 500.0],
            "bounties_given": [0.0, 50.0],
            "bounties_collected": [100.0, 0.0],
            "team_bounties_presence_pct": [np.nan, 40.0],
            "deaths_by_enemy_jungler_at_15": [0.0, 1.0],
            "gold_diff_at_15": [500.0, -200.0],
            "cs_diff_at_15": [20.0, -5.0],
            "level_diff_at_15": [1.0, -1.0],
            "kills_at_15": [2.0, 0.0],
            "deaths_at_15": [0.0, 1.0],
            "assists_at_15": [1.0, 2.0],
            "opp_kills_on_me_at_15": [0.0, 1.0],
            "opp_kills_on_teammates_at_15": [2.0, 0.0],
            "level_6_seconds": [300.0, 450.0],
            "item_1_time_diff_vs_opp_sec": [-60.0, 30.0],
            "turret_plates_taken": [5.0, 1.0],
            "opp_turret_plates_taken": [2.0, 3.0],
            # Stage 2.5 new early lane / process features.
            "my_lane_support_balance_15_pct": [10.0, np.nan],
            "sup_roam_presence_15_pct": [np.nan, 25.0],
            "jg_lane_pressure_15_pct": [np.nan, np.nan],
            "ally_jg_my_lane_presence_15_pct": [12.0, np.nan],
            "enemy_jg_my_lane_presence_15_pct": [8.0, np.nan],
            "ally_sup_my_lane_presence_15_pct": [15.0, np.nan],
            "enemy_sup_my_lane_presence_15_pct": [9.0, np.nan],
            "lane_minions_first_10m": [80, 10],
            "jungle_cs_first_10m": [0.0, 20.0],
            "max_cs_adv_lane_opp": [15.0, 2.0],
            "effective_heal_and_shielding": [3000.0, 600.0],
            "save_ally_from_death": [5.0, 2.0],
            "control_ward_river_enemy_half_pct": [40.0, 55.0],
            "dodge_skillshots_small_window": [12, 3],
            "land_skillshots_early": [20, 4],
            "hoarding_1400g_minutes_pct": [5.0, 12.0],
            "dead_time_pct": [8.0, 12.0],
            "first_dragon_presence": [True, False],
            "first_voidgrubs_presence": [False, True],
            # Forbidden raw / team / tier columns that must never enter X.
            "kills": [9, 1],
            "assists": [10, 12],
            "kda": [3.0, 1.0],
            "gpm": [450.0, 280.0],
            "gold_earned": [13500.0, 2800.0],
            "damage_to_turrets": [6000.0, 600.0],
            "damage_taken": [20000.0, 15000.0],
            "total_cc_dealt_sec": [100.0, 20.0],
            "vision_score": [36.0, 20.0],
            "team_bounties_total": [1000, 0],
            "team_kill_bounties_total": [500, 0],
            "team_gold_diff_at_15": [1200, 1200],
            "team_kills_at_15": [12, 12],
            "team_gold_pct": [20.0, 25.0],
            "team_damage_pct": [25.0, 10.0],
            "top_gold_diff_at_15": [500, 0],
            "reached_31m": [True, False],
            "queue_id": [420, 420],
            "primary_rune_id": [8010, 8010],
            "champion": ["Ahri", "Lulu"],
            "tier_label": ["GOLD", "GOLD"],
            "tier_numeric": [4, 4],
        }
    )


def test_clean_individual_feature_mode_excludes_all_proxies_tier_and_champion(demo_df):
    cols = select_feature_columns(
        demo_df,
        feature_mode="clean_individual",
        categorical_features=["position"],
    )
    assert list(cols) == list(CLEAN_INDIVIDUAL_FEATURES)
    assert "position" in cols and "champion" not in cols
    for forbidden in TEAM_AND_OUTCOME_PROXIES:
        assert forbidden not in cols, forbidden
    for forbidden in ("tier", "tier_label", "tier_numeric", "player_rank"):
        assert forbidden not in cols, forbidden
    assert find_team_or_outcome_proxies(cols) == []
    assert find_leaky_columns(cols) == []
    assert_no_leaky_columns(cols)
    assert_no_team_or_outcome_proxies(cols)

    enriched = add_clean_individual_features(demo_df)
    X = prepare_feature_frame(enriched, cols, ["position"])
    assert list(X.columns) == list(CLEAN_INDIVIDUAL_FEATURES)
    assert not any(c in X.columns for c in TEAM_AND_OUTCOME_PROXIES)
    assert "tier_numeric" not in X.columns and "tier_label" not in X.columns
    assert X["position"].map(lambda v: isinstance(v, str)).all()

    # Explicitly requesting a team/outcome proxy or tier label must raise.
    for forbidden in ("team_bounties_total", "kills", "gpm", "tier_numeric", "tier_label"):
        with pytest.raises(LeakageError):
            select_feature_columns(
                demo_df,
                feature_cols=["dpm", forbidden],
                feature_mode="clean_individual",
            )
    # Optional champion one-hot can be enabled explicitly but is off by default.
    with_champ = select_feature_columns(
        demo_df,
        feature_mode="clean_individual",
        include_champion=True,
    )
    assert "champion" in with_champ


def test_add_clean_individual_features_formulas_are_deterministic():
    raw = _clean_formula_frame()
    out = add_clean_individual_features(raw)
    row0 = out.iloc[0]
    row1 = out.iloc[1]

    assert row0["cspm"] == pytest.approx(180.0 / 30.0)
    assert row0["dpm"] == pytest.approx(30000.0 / 30.0)
    assert row0["turret_dpm"] == pytest.approx(6000.0 / 30.0)
    assert row0["dgr"] == pytest.approx(25.0 / 20.0)
    assert row0["vision_per_m"] == pytest.approx(36.0 / 30.0)
    assert row0["wards_placed_per_m"] == pytest.approx(12.0 / 30.0)
    assert row0["wards_cleared_per_m"] == pytest.approx(6.0 / 30.0)
    assert row0["control_wards_per_m"] == pytest.approx(3.0 / 30.0)
    assert row0["cc_per_m"] == pytest.approx(45.0 / 30.0)
    assert row0["mitigated_per_m"] == pytest.approx(18000.0 / 30.0)
    assert row0["kill_participation_pct"] == pytest.approx(60.0)
    assert row0["deaths_per_30m"] == pytest.approx(0.0)
    assert row0["deaths_before_obj_per_30m"] == pytest.approx(3.0)
    assert row0["isolated_deaths_per_30m"] == pytest.approx(1.0)
    assert row0["solo_deaths_per_30m"] == pytest.approx(2.0)
    assert row0["never_died"] == pytest.approx(1.0)
    assert row0["first_death_sec_filled"] == pytest.approx(1800.0)
    assert row0["gold_unspent_at_death_avg"] == pytest.approx(0.0)
    # Stage 2.5: missing presence is neutrally imputed to 50, no indicator flag.
    assert row0["team_bounties_presence_pct"] == pytest.approx(50.0)
    assert "has_team_bounties" not in out.columns
    assert row0["plates_diff"] == pytest.approx(3.0)
    assert row0["position"] == "MID"
    # New Stage 2.5 features: per-minute / per-30m normalisations + role fills.
    assert row0["effective_heal_and_shielding"] == pytest.approx(3000.0 / 30.0)
    assert row1["effective_heal_and_shielding"] == pytest.approx(600.0 / 10.0)
    assert row0["save_ally_from_death"] == pytest.approx(5.0)
    assert row1["save_ally_from_death"] == pytest.approx(2.0 / 10.0 * 30.0)
    assert row0["my_lane_support_balance_15_pct"] == pytest.approx(10.0)
    assert row1["my_lane_support_balance_15_pct"] == pytest.approx(0.0)  # SUPPORT
    assert row0["sup_roam_presence_15_pct"] == pytest.approx(0.0)
    assert row1["sup_roam_presence_15_pct"] == pytest.approx(25.0)
    assert row0["jg_lane_pressure_15_pct"] == pytest.approx(0.0)
    assert row0["ally_jg_my_lane_presence_15_pct"] == pytest.approx(12.0)
    assert row1["ally_jg_my_lane_presence_15_pct"] == pytest.approx(0.0)
    assert row0["first_dragon_presence"] == pytest.approx(1.0)
    assert row1["first_voidgrubs_presence"] == pytest.approx(1.0)
    assert row0["lane_minions_first_10m"] == pytest.approx(80.0)

    assert row1["dpm"] == pytest.approx(6000.0 / 10.0)
    assert row1["dgr"] == pytest.approx(10.0 / 25.0)
    assert row1["deaths_per_30m"] == pytest.approx(6.0)
    assert row1["deaths_before_obj_per_30m"] == pytest.approx(3.0)
    assert row1["isolated_deaths_per_30m"] == pytest.approx(6.0)
    assert row1["solo_deaths_per_30m"] == pytest.approx(3.0)
    assert row1["never_died"] == pytest.approx(0.0)
    assert row1["first_death_sec_filled"] == pytest.approx(120.0)
    assert row1["gold_unspent_at_death_avg"] == pytest.approx(500.0)
    assert row1["team_bounties_presence_pct"] == pytest.approx(40.0)
    assert row1["plates_diff"] == pytest.approx(-2.0)
    # dgr denominator is floored at max(1.0, team_gold_pct).
    raw_floor = raw.iloc[[0]].copy()
    raw_floor["team_gold_pct"] = 0.0
    out_floor = add_clean_individual_features(raw_floor)
    assert out_floor.iloc[0]["dgr"] == pytest.approx(25.0)

    # Idempotent and does not add forbidden columns to the clean feature list.
    twice = add_clean_individual_features(out)
    for column in CLEAN_INDIVIDUAL_NUMERIC:
        np.testing.assert_allclose(
            out[column].to_numpy(dtype=float),
            twice[column].to_numpy(dtype=float),
            equal_nan=True,
        )


def test_skill_head_features_exclude_tier_and_proxies():
    assert list(SKILL_HEAD_FEATURES) == [*list(SKILL_HEAD_NUMERIC), "position"]
    for forbidden in (
        "tier",
        "tier_label",
        "tier_numeric",
        "player_rank",
        "win",
        "has_team_bounties",
        "team_bounties_presence_pct",
        "turret_dpm",
        "bounties_given",
        "bounties_collected",
    ):
        assert forbidden not in SKILL_HEAD_FEATURES, forbidden
    assert find_team_or_outcome_proxies(SKILL_HEAD_FEATURES) == []
    assert find_leaky_columns(SKILL_HEAD_FEATURES) == []
    # Stage 2.5 new execution / process features are present.
    for expected in (
        "lane_minions_first_10m",
        "jungle_cs_first_10m",
        "effective_heal_and_shielding",
        "save_ally_from_death",
        "control_ward_river_enemy_half_pct",
        "dodge_skillshots_small_window",
        "land_skillshots_early",
        "hoarding_1400g_minutes_pct",
        "dead_time_pct",
        "first_dragon_presence",
        "first_voidgrubs_presence",
    ):
        assert expected in SKILL_HEAD_FEATURES


def test_early_clean_regime_excludes_late_features_and_rejects_explicit():
    raw = _clean_formula_frame()
    full_cols = select_feature_columns(
        raw, feature_mode="clean_individual", categorical_features=["position"]
    )
    early_cols = select_feature_columns(
        raw,
        feature_mode="clean_individual_early",
        categorical_features=["position"],
    )
    assert "turret_dpm" in full_cols
    assert "bounties_given" in full_cols and "bounties_collected" in full_cols
    assert "team_bounties_presence_pct" in full_cols
    for late in ("turret_dpm", "bounties_given", "bounties_collected", "team_bounties_presence_pct"):
        assert late not in early_cols
    assert "has_team_bounties" not in early_cols
    assert "my_lane_support_balance_15_pct" in early_cols
    assert "effective_heal_and_shielding" in early_cols
    with pytest.raises(LeakageError):
        select_feature_columns(
            raw,
            feature_cols=["dpm", "turret_dpm"],
            feature_mode="clean_individual_early",
        )
    # The neutral imputation removes the missing-indicator leak for team bounties.
    from src.features import build_preprocessor, split_feature_types

    enriched = add_clean_individual_features(raw)
    numeric, categorical = split_feature_types(enriched, early_cols, ["position"])
    prep = build_preprocessor(numeric, categorical, add_missing_indicator=True)
    X = prepare_feature_frame(enriched, early_cols, categorical)
    prep.fit(X)
    names = [str(n) for n in prep.get_feature_names_out()]
    assert not any("team_bounties_presence_pct" in n and "missingindicator" in n for n in names)


def test_stage25_new_features_are_in_clean_individual():
    for name in (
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
    ):
        assert name in CLEAN_INDIVIDUAL_NUMERIC, name
        assert name in CLEAN_INDIVIDUAL_FEATURES, name
    assert "has_team_bounties" not in CLEAN_INDIVIDUAL_FEATURES
    assert "my_lane_support_balance_15_pct" in build_stage2_feature_frame(
        _clean_formula_frame()
    ).columns
    assert "my_lane_support_balance_15_pct" in DEFAULT_DECONFOUNDER_NUMERIC


def test_stage2_context_features_are_not_in_clean_selection():
    frame = build_stage2_feature_frame(_clean_formula_frame())
    assert "allies_gd15" in frame.columns and "allies_kills_15" in frame.columns
    assert frame.iloc[0]["allies_gd15"] == pytest.approx(1200.0 - 500.0)
    assert frame.iloc[0]["allies_kills_15"] == pytest.approx(12.0 - 2.0)
    cols = select_feature_columns(frame, feature_mode="clean_individual")
    assert "allies_gd15" not in cols and "allies_kills_15" not in cols


def test_oof_residualizer_is_match_grouped_and_does_not_leak_own_match():
    rng = np.random.default_rng(7)
    rows = []
    for m in range(25):
        match_id = f"M{m:03d}"
        pos_base = rng.normal(0.0, 1.0)
        allies_gd15 = float(rng.normal(0.0, 500.0))
        allies_kills_15 = float(rng.integers(0, 8))
        duration = float(rng.integers(1200, 2400))
        for slot in range(4):
            rows.append(
                {
                    "match_id": match_id,
                    "position": ["TOP", "JUNGLE", "MID", "BOTTOM"][slot],
                    "allies_gd15": allies_gd15,
                    "allies_kills_15": allies_kills_15,
                    "duration_seconds": duration,
                    "dpm": 500.0
                    + 0.02 * allies_gd15
                    + 10.0 * pos_base
                    + rng.normal(0.0, 20.0),
                    "gold_diff_at_15": 100.0
                    + 0.15 * allies_gd15
                    + 25.0 * allies_gd15 * 0.0
                    + rng.normal(0.0, 50.0),
                }
            )
    frame = pd.DataFrame(rows)

    def make_ridge(seed: int) -> LinearRegression:
        return LinearRegression()

    residualizer = OOFResidualizer(
        target_columns=("dpm", "gold_diff_at_15"),
        confounder_numeric=("allies_gd15", "allies_kills_15", "duration_seconds"),
        n_splits=5,
        seed=42,
        estimator_factory=make_ridge,
    )
    residuals = residualizer.fit_transform(frame, group_col="match_id")
    assert list(residuals.columns) == ["resid_dpm", "resid_gold_diff_at_15"]
    assert residuals.attrs["oof"] is True
    assert residuals.attrs["n_splits"] == 5
    fold_ids = residuals.attrs["fold_ids"]
    assert len(fold_ids) == len(frame)
    assert (fold_ids >= 0).all()
    # Every match must lie entirely in one fold (no match_id leakage across folds).
    match_folds = pd.DataFrame({"match_id": frame["match_id"], "fold": fold_ids})
    assert (match_folds.groupby("match_id")["fold"].nunique() == 1).all()
    assert np.isfinite(residuals.to_numpy(dtype=float)).all()
    assert residuals["resid_dpm"].mean() == pytest.approx(0.0, abs=5.0)

    # Perturbing the target of one match must not change that match's OOF
    # prediction (Yhat = Y - residual); its fold model never saw the match.
    changed = frame.copy()
    target_match = changed["match_id"].iloc[0]
    mask = changed["match_id"] == target_match
    changed.loc[mask, "dpm"] = changed.loc[mask, "dpm"] + 1000.0
    changed_residualizer = OOFResidualizer(
        target_columns=("dpm", "gold_diff_at_15"),
        confounder_numeric=("allies_gd15", "allies_kills_15", "duration_seconds"),
        n_splits=5,
        seed=42,
        estimator_factory=make_ridge,
    )
    changed_residuals = changed_residualizer.fit_transform(changed, group_col="match_id")
    base_pred = frame.loc[mask, "dpm"].to_numpy() - residuals.loc[mask, "resid_dpm"].to_numpy()
    changed_pred = changed.loc[mask, "dpm"].to_numpy() - changed_residuals.loc[
        mask, "resid_dpm"
    ].to_numpy()
    np.testing.assert_allclose(base_pred, changed_pred, rtol=0, atol=1e-8)
    # And the residual for the perturbed match moved by exactly the added target.
    np.testing.assert_allclose(
        changed_residuals.loc[mask, "resid_dpm"].to_numpy()
        - residuals.loc[mask, "resid_dpm"].to_numpy(),
        1000.0,
        atol=1e-8,
    )

    # Transform on held-out rows uses fold models, never throws.
    heldout = frame.iloc[:4].copy()
    heldout["match_id"] = "M_HELDOUT"
    transformed = residualizer.transform(heldout)
    assert list(transformed.columns) == ["resid_dpm", "resid_gold_diff_at_15"]
    assert transformed.shape == (4, 2)
    assert np.isfinite(transformed.to_numpy(dtype=float)).all()


def test_double_ml_robinson_returns_finite_grouped_estimates():
    rng = np.random.default_rng(11)
    rows = []
    for m in range(48):
        match_id = f"D{m:03d}"
        conf = float(rng.normal(0.0, 1.0))
        w_team = float(rng.normal(0.0, 1.0))
        gold_diff = 300.0 * w_team + rng.normal(0.0, 100.0)
        duration = float(rng.integers(1300, 2200))
        for slot in range(4):
            t = conf + 0.5 * w_team + rng.normal(0.0, 1.0)
            p = 1.0 / (1.0 + np.exp(-(0.2 * conf - 0.15 * t + 0.1 * w_team)))
            rows.append(
                {
                    "match_id": match_id,
                    "position": ["TOP", "JUNGLE", "MID", "BOTTOM"][slot],
                    "allies_gd15": 400.0 * w_team,
                    "allies_kills_15": 2.0 * w_team,
                    "gold_diff_at_15": gold_diff,
                    "duration_seconds": duration,
                    "deaths_before_obj_per_30m": float(t),
                    "win": int(rng.random() < p),
                }
            )
    frame = pd.DataFrame(rows)
    result = double_ml_robinson(
        frame,
        treatment_col="deaths_before_obj_per_30m",
        outcome_col="win",
        n_splits=5,
        seed=42,
    )
    for key in ("theta", "se", "ate_pp", "se_pp", "ci_low_pp", "ci_high_pp"):
        assert np.isfinite(result[key]), key
    assert result["se"] >= 0.0
    assert result["ci_low_pp"] <= result["ate_pp"] <= result["ci_high_pp"]
    assert result["n_matches"] == 48
    assert result["n_rows"] == 48 * 4
    # Effect of deaths before objective should be negative in this synthetic DGP.
    assert result["ate_pp"] < 0.0
