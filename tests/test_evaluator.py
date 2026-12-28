"""Unit tests for the unified Validation Harness and leaderboard."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.evaluator import (
    ALL_METRICS,
    LEADERBOARD_COLUMNS,
    METRIC_GROUPS,
    EvaluationResult,
    ValidationHarness,
    compute_rank_metrics,
    compute_split_half_metrics,
    compute_teacher_fidelity,
    compute_teammate_corr,
    compute_win_metrics,
    evaluate_predictions,
    load_leaderboard,
    update_leaderboard,
)
from src.splits import make_stability_eval
from src.tracker import ExperimentTracker


# ---------------------------------------------------------------------------
# Win metrics
# ---------------------------------------------------------------------------


def test_win_metrics_perfect_and_known_values():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.1, 0.9, 0.9])
    metrics = compute_win_metrics(y, p)
    assert metrics["win_roc_auc"] == pytest.approx(1.0)
    assert metrics["win_brier"] == pytest.approx(0.01)
    assert metrics["win_logloss"] == pytest.approx(-math.log(0.9))


def test_win_metrics_edge_cases():
    # Perfectly confident probabilities are clipped -> finite logloss/brier.
    metrics = compute_win_metrics([0, 1], [0.0, 1.0])
    assert metrics["win_roc_auc"] == pytest.approx(1.0)
    assert np.isfinite(metrics["win_logloss"])
    assert metrics["win_brier"] == pytest.approx(0.0, abs=1e-9)
    # Single class -> AUC undefined, logloss/brier still computed.
    single = compute_win_metrics([1, 1, 1], [0.7, 0.8, 0.9])
    assert single["win_roc_auc"] is None
    assert single["win_brier"] is not None
    # Empty / mismatched input.
    assert all(v is None for v in compute_win_metrics([], []).values())
    with pytest.raises(ValueError):
        compute_win_metrics([0, 1], [0.5])


# ---------------------------------------------------------------------------
# Rank discrimination
# ---------------------------------------------------------------------------


def _rank_frame(invert: bool = False, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for tier in range(1, 11):
        for player in range(5):
            player_id = f"p{tier}_{player}"
            for game in range(4):
                score = (11 - tier if invert else tier) * 10 + rng.normal(0, noise)
                rows.append(
                    {
                        "player_id": player_id,
                        "player_rank": tier,
                        "score": float(score),
                    }
                )
    return pd.DataFrame(rows)


def test_rank_metrics_strong_and_inverted_models():
    strong = _rank_frame(invert=False, noise=1.0)
    result, details = compute_rank_metrics(strong, strong["score"], player_col="player_id")
    assert result["rank_spearman"] > 0.95
    assert result["adjacent_tier_auc"] > 0.95
    assert details["rank_level"] == "player"
    assert len(details["adjacent_tier_pairs"]) == 9

    inverted = _rank_frame(invert=True, noise=1.0)
    result_inv, _ = compute_rank_metrics(
        inverted, inverted["score"], player_col="player_id"
    )
    assert result_inv["rank_spearman"] < -0.95
    assert result_inv["adjacent_tier_auc"] < 0.05


def test_rank_metrics_uses_tier_names_and_row_fallback():
    frame = pd.DataFrame(
        {
            "tier": ["Iron", "Bronze", "Silver", "Gold", "Platinum", "Emerald", "Diamond", "Master", "Grandmaster", "Challenger"] * 3,
        }
    )
    frame["score"] = frame["tier"].map(
        {"Iron": 1, "Bronze": 2, "Silver": 3, "Gold": 4, "Platinum": 5, "Emerald": 6, "Diamond": 7, "Master": 8, "Grandmaster": 9, "Challenger": 10}
    ) * 5.0
    result, details = compute_rank_metrics(frame, frame["score"], player_col=None)
    assert result["rank_spearman"] == pytest.approx(1.0)
    assert result["adjacent_tier_auc"] == pytest.approx(1.0)
    assert details["rank_level"] == "row"


def test_rank_metrics_missing_rank_column_returns_none():
    frame = pd.DataFrame({"score": [1.0, 2.0, 3.0, 4.0]})
    result, details = compute_rank_metrics(frame, frame["score"], player_col=None)
    assert result["rank_spearman"] is None
    assert result["adjacent_tier_auc"] is None
    assert details["n_rank_rows"] == 0


# ---------------------------------------------------------------------------
# Split-Half stability
# ---------------------------------------------------------------------------


def _stability_frame(n_players: int = 70, n_games: int = 26) -> pd.DataFrame:
    rows = []
    for p in range(n_players):
        for g in range(n_games):
            rows.append(
                {
                    "player_id": f"s{p:03d}",
                    "match_id": f"m{p:03d}_{g:02d}",
                    "game_start_timestamp": 1_700_000_000 + p * 100_000 + g * 60,
                    "cohort": "stability",
                }
            )
    return pd.DataFrame(rows)


def test_split_half_consistent_vs_noise_scores():
    df = _stability_frame()
    split = make_stability_eval(df, min_matches=25)
    assert split.summary()["n_players"] == 70
    effect_map = {pid: float((i * 37 % 70) - 35) for i, pid in enumerate(split.player_ids)}

    # Consistent player effect + tiny noise -> high split-half correlation.
    rng = np.random.default_rng(1)
    consistent = pd.Series(
        [effect_map[pid] + rng.normal(0, 0.5) for pid in df["player_id"]],
        index=df.index,
        dtype=float,
    )
    metrics, means, details = compute_split_half_metrics(split, consistent)
    assert metrics["split_half_r"] > 0.9
    assert metrics["split_half_spearman"] > 0.9
    assert details["n_players"] == 70
    assert len(means) == 70
    assert {"player_id", "even_score", "odd_score"}.issubset(means.columns)

    # Pure per-game noise -> correlation near zero.
    noise = pd.Series(rng.normal(0, 1, size=len(df)), index=df.index, dtype=float)
    metrics_noise, _, _ = compute_split_half_metrics(split, noise)
    assert metrics_noise["split_half_r"] is not None
    assert abs(metrics_noise["split_half_r"]) < 0.35

    # Missing split / empty scores -> None metrics, no crash.
    none_metrics, empty_means, _ = compute_split_half_metrics(None, consistent)
    assert all(v is None for v in none_metrics.values()) and empty_means.empty

    # Partial score coverage (e.g. accidentally passing only test-subset scores
    # against a full-cohort stability split) must be visible in details/warning.
    partial = consistent.iloc[:20]
    with pytest.warns(UserWarning, match="missing"):
        _, _, partial_details = compute_split_half_metrics(split, partial)
    assert partial_details["n_rows_missing_index"] == len(df) - 20
    assert partial_details["score_coverage"] < 1.0


def test_split_half_excludes_players_with_one_half_missing():
    rows = []
    for i in range(3):
        rows.append({"row_index": i, "row_pos": i, "player_id": "A", "match_id": f"A{i}", "game_order": i, "parity": "even" if i % 2 == 0 else "odd", "match_time": i})
    # Player B only has even games.
    for i in range(3, 5):
        rows.append({"row_index": i, "row_pos": i, "player_id": "B", "match_id": f"B{i}", "game_order": 0, "parity": "even", "match_time": i})
    from src.splits import StabilityEvalSplit

    split = StabilityEvalSplit(rows=pd.DataFrame(rows), player_ids=["A", "B"], min_matches=2)
    scores = pd.Series([1.0, 2.0, 3.0, 5.0, 6.0])
    metrics, means, details = compute_split_half_metrics(split, scores)
    assert details["n_players"] == 1
    assert metrics["split_half_r"] is None  # <3 players with both halves
    assert means["player_id"].tolist() == ["A"]


# ---------------------------------------------------------------------------
# Teammate independence
# ---------------------------------------------------------------------------


def _team_frame(n_matches: int = 30):
    rows = []
    for m in range(n_matches):
        for team in (100, 200):
            for slot in range(5):
                rows.append(
                    {
                        "match_id": f"M{m:03d}",
                        "team_id": team,
                        "player_id": f"M{m}_{team}_{slot}",
                    }
                )
    return pd.DataFrame(rows)


def test_teammate_corr_matches_manual_calculation():
    df = _team_frame(4)
    rng = np.random.default_rng(5)
    scores = pd.Series(rng.normal(size=len(df)))
    corr, details = compute_teammate_corr(df, scores, n_teammates=4, seed=1)
    assert details["n_pairs"] == len(df)

    df2 = df.copy()
    df2["score"] = scores.to_numpy()
    own, mates = [], []
    for _, group in df2.groupby(["match_id", "team_id"]):
        values = group["score"].to_numpy()
        for i in range(len(values)):
            own.append(values[i])
            mates.append(np.mean([values[j] for j in range(len(values)) if j != i]))
    expected = float(np.corrcoef(own, mates)[0, 1])
    assert corr == pytest.approx(expected, abs=1e-9)


def test_teammate_corr_excludes_self_not_team_mean_including_self():
    df = _team_frame(80)
    rng = np.random.default_rng(123)
    scores = pd.Series(rng.normal(size=len(df)), dtype=float)
    corr, details = compute_teammate_corr(df, scores, n_teammates=4, seed=1)

    df2 = df.copy()
    df2["score"] = scores.to_numpy()
    own, mates_excl, mates_incl = [], [], []
    for _, group in df2.groupby(["match_id", "team_id"]):
        values = group["score"].to_numpy()
        for i in range(len(values)):
            own.append(values[i])
            others = [values[j] for j in range(len(values)) if j != i]
            mates_excl.append(np.mean(others))
            # Buggy variant: mean of all 5 including the player themself.
            mates_incl.append(np.mean(values))
    expected_excl = float(np.corrcoef(own, mates_excl)[0, 1])
    buggy_incl = float(np.corrcoef(own, mates_incl)[0, 1])
    assert corr == pytest.approx(expected_excl, abs=1e-9)
    assert details["n_pairs"] == len(df)
    # Independent scores: self-inclusion creates strong artificial autocorrelation.
    assert buggy_incl > 0.25
    assert abs(buggy_incl - corr) > 0.20


def test_rank_metrics_nan_tier_numeric_and_role_stratification():
    rows = []
    rng = np.random.default_rng(4)
    offsets = {"MID": 0.0, "SUPPORT": 100.0}
    for role, offset in offsets.items():
        for tier in range(1, 6):
            for player in range(4):
                pid = f"{role}_t{tier}_p{player}"
                for game in range(2):
                    rows.append(
                        {
                            "player_id": pid,
                            "position": role,
                            "tier_numeric": float(tier),
                            "score": tier * 10.0 + offset + rng.normal(0, 0.2),
                        }
                    )
    # Add rows with missing tier_numeric -> must be ignored, not crash.
    for i in range(4):
        rows.append(
            {
                "player_id": f"unknown_{i}",
                "position": "MID",
                "tier_numeric": np.nan,
                "score": float(i),
            }
        )
    frame = pd.DataFrame(rows)
    result, details = compute_rank_metrics(
        frame, frame["score"], rank_col="tier_numeric", player_col="player_id"
    )
    assert details["n_rank_rows"] == len(frame) - 4
    assert details["role_stratified"] is True
    assert details["rank_level"] == "player_role"
    assert set(details["roles_used"]) == {"MID", "SUPPORT"}
    assert result["rank_spearman"] > 0.90
    assert result["adjacent_tier_auc"] > 0.95
    assert len(details["adjacent_tier_pairs"]) == 4  # tiers 1..5 -> 4 adjacent pairs


def test_within_tier_teammate_corr_removes_match_tier_main_effect():
    from src.evaluator import compute_within_tier_teammate_corr

    tiers = [
        "IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM",
        "EMERALD", "DIAMOND", "MASTER", "GRANDMASTER", "CHALLENGER",
    ]
    rng = np.random.default_rng(123)
    rows = []
    for t_idx, tier in enumerate(tiers):
        for m in range(30):
            match_id = f"T{t_idx}_{m}"
            for team in (100, 200):
                for slot in range(5):
                    rows.append(
                        {
                            "match_id": match_id,
                            "team_id": team,
                            "tier_label": tier,
                            "player_id": f"{match_id}_{team}_{slot}",
                        }
                    )
    df = pd.DataFrame(rows)
    tier_effect = df["tier_label"].map({t: (i + 1) * 10.0 for i, t in enumerate(tiers)})
    independent = pd.Series(
        tier_effect.to_numpy() + rng.normal(0, 1.0, size=len(df)),
        index=df.index,
    )
    raw_corr, _ = compute_teammate_corr(df, independent, seed=7)
    within_corr, details = compute_within_tier_teammate_corr(
        df, independent, tier_col="tier_label", seed=7
    )
    assert raw_corr is not None and raw_corr > 0.95
    assert within_corr is not None
    assert abs(within_corr) < 0.12
    assert details["n_tiers"] == 10
    assert details["n_pairs"] == len(df)

    # Shared team strength inside the same tier must still be detected.
    team_effect = {
        (m, team): float(rng.normal(0, 5))
        for m in df["match_id"].unique()
        for team in (100, 200)
    }
    shared_within = pd.Series(
        [
            row.tier_label_i * 10.0 + team_effect[(row.match_id, row.team_id)] + rng.normal(0, 0.2)
            for row in df.assign(
                tier_label_i=df["tier_label"].map({t: i + 1 for i, t in enumerate(tiers)})
            ).itertuples()
        ],
        index=df.index,
    )
    shared_within_corr, _ = compute_within_tier_teammate_corr(
        df, shared_within, tier_col="tier_label", seed=7
    )
    assert shared_within_corr is not None and shared_within_corr > 0.7


def test_player_rank_spearman_reported_in_details():
    df = _full_eval_frame()
    split = make_stability_eval(df, min_matches=25)
    rng = np.random.default_rng(9)
    score = df["player_rank"] * 5.0 + rng.normal(0, 2.0, size=len(df))
    eval_df = df.copy()
    eval_df["score"] = score
    eval_df["win_prob"] = np.clip(0.5 + (df["win"] - 0.5) * 0.3, 0.01, 0.99)
    result = evaluate_predictions(
        "rank_stability_check",
        eval_df,
        scores=eval_df["score"],
        win_prob=eval_df["win_prob"],
        stability_split=split,
        stability_min_matches=25,
    )
    details = result.details
    assert "player_rank_spearman" in details
    assert details["player_rank_spearman"] is not None
    assert details["player_rank_spearman"] > 0.7
    assert details["player_rank_spearman_details"]["n_players"] >= 40
    assert result.metrics["within_tier_teammate_corr"] is not None


def test_player_rank_spearman_alignment_uses_row_index_for_subset_split():
    """Regression for the 0.0736 bug: pinned stability row_pos is subset-local.

    A stability split built on a filtered sub-frame has original ``row_index``
    labels (e.g. 100..) and subset-local ``row_pos`` (0..).  Ranking must align
    by ``row_index`` labels against the full frame, not by ``row_pos``.
    """
    from src.evaluator import compute_player_rank_spearman

    base = _full_eval_frame(n_players=40, n_games=26)
    padding = base.iloc[:100].copy()
    padding["match_id"] = "PAD_" + padding["match_id"]
    padding["player_id"] = "PAD_" + padding["player_id"]
    padding["win"] = 0
    full_df = pd.concat([padding, base], ignore_index=True)
    subset = full_df.iloc[len(padding) :].copy()
    # Positions make role diagnostics available.
    roles = ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"]
    full_df["position"] = [
        roles[int(str(pid)[-3:]) % 5] if not str(pid).startswith("PAD_") else "MID"
        for pid in full_df["player_id"]
    ]
    subset["position"] = full_df.iloc[len(padding) :]["position"].to_numpy()
    split = make_stability_eval(subset, min_matches=25)
    assert len(split.rows) > 0
    assert not np.array_equal(
        split.rows["row_index"].to_numpy(), split.rows["row_pos"].to_numpy()
    )
    rng = np.random.default_rng(13)
    score_full = pd.Series(
        full_df["player_rank"] * 5.0 + rng.normal(0, 1.0, size=len(full_df)),
        index=full_df.index,
        dtype=float,
    )
    rho, details = compute_player_rank_spearman(
        split, score_full, full_df, rank_col="player_rank", player_col="player_id"
    )
    assert details["rank_alignment"] == "row_index_labels"
    assert rho is not None and rho > 0.9
    assert set(details["by_role"]) >= {"TOP", "MID", "SUPPORT"}
    assert details["role_adjusted"] is not None and details["role_adjusted"] > 0.8


def test_evaluate_predictions_test_no_afk_slice_and_role_details():
    df = _full_eval_frame(n_players=60, n_games=26)
    roles = ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"]
    df["position"] = [
        roles[int(str(pid)[-3:]) % 5] for pid in df["player_id"]
    ]
    df["had_afk_teammate"] = False
    # One AFK-flagged match: all 10 players of that match are excluded by match_id.
    afk_match = df["match_id"].iloc[0]
    df.loc[df["match_id"] == afk_match, "had_afk_teammate"] = True
    split = make_stability_eval(df, min_matches=25)
    rng = np.random.default_rng(17)
    score = df["player_rank"] * 5.0 + rng.normal(0, 1.0, size=len(df))
    # Deliberately corrupt scores inside the AFK match.
    score.loc[df["match_id"] == afk_match] = -1000.0
    eval_df = df.copy()
    eval_df["score"] = score
    eval_df["win_prob"] = np.clip(0.5 + (df["win"] - 0.5) * 0.3, 0.01, 0.99)
    result = evaluate_predictions(
        "afk_slice_check",
        eval_df,
        scores=eval_df["score"],
        win_prob=eval_df["win_prob"],
        stability_split=split,
        stability_min_matches=25,
    )
    details = result.details
    clean = details["test_no_afk"]
    assert clean["available"] is True
    assert clean["n_excluded_matches"] == 1
    assert clean["n_excluded_rows"] == 10
    assert clean["n_rows"] == len(eval_df) - 10
    assert clean["metrics"]["rank_spearman"] > result.metrics["rank_spearman"]
    assert clean["metrics"]["rank_spearman"] > 0.8
    assert clean["metrics"]["teammate_corr"] is not None
    assert "player_rank_spearman_by_role" in details
    assert isinstance(details["player_rank_spearman_by_role"], dict)
    assert details["player_rank_spearman_role_adjusted"] is not None
    # Missing AFK column -> explicit unavailable reason, no crash.
    no_afk = eval_df.drop(columns=["had_afk_teammate"])
    res_missing = evaluate_predictions("no_afk_col", no_afk, scores=no_afk["score"])
    assert res_missing.details["test_no_afk"]["available"] is False
    assert res_missing.details["test_no_afk"]["reason"] == "missing_had_afk_teammate_column"


def test_update_leaderboard_emits_no_pandas4_fillna_warning(tmp_path):
    import warnings

    path = tmp_path / "reports" / "leaderboard.csv"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        update_leaderboard(
            {"model_name": "m1", "experiment_name": "e1", **_sample_metrics(0.8, 0.3)},
            path,
        )
        update_leaderboard(
            {"model_name": "m1", "experiment_name": "e1", **_sample_metrics(0.85, 0.4)},
            path,
        )
    pandas4 = [w for w in caught if type(w.message).__name__ == "Pandas4Warning"]
    assert pandas4 == []


def test_teammate_corr_shared_team_score_is_one_and_independent_is_near_zero():
    df = _team_frame(60)
    rng = np.random.default_rng(11)
    team_values = {
        (f"M{m:03d}", team): float(rng.normal())
        for m in range(60)
        for team in (100, 200)
    }
    shared = pd.Series(
        [team_values[(row.match_id, row.team_id)] for row in df.itertuples()], dtype=float
    )
    corr_shared, _ = compute_teammate_corr(df, shared, seed=2)
    assert corr_shared == pytest.approx(1.0, abs=1e-9)

    independent = pd.Series(rng.normal(size=len(df)))
    corr_ind, _ = compute_teammate_corr(df, independent, seed=2)
    assert corr_ind is not None
    assert abs(corr_ind) < 0.15
    assert abs(corr_ind) < abs(corr_shared)

    # Missing team column -> None instead of crash.
    corr_missing, details = compute_teammate_corr(
        df.drop(columns=["team_id"]), independent, team_col=None, seed=2
    )
    assert corr_missing is None
    assert details["reason"] == "missing_match_or_team_column"


# ---------------------------------------------------------------------------
# Teacher fidelity
# ---------------------------------------------------------------------------


def test_teacher_fidelity_perfect_negative_and_missing():
    teacher = np.linspace(0, 100, 50)
    perfect = compute_teacher_fidelity(teacher, teacher)
    assert perfect["teacher_fidelity_r2"] == pytest.approx(1.0)
    assert perfect["teacher_fidelity_spearman"] == pytest.approx(1.0)

    # Monotone affine transform: rank fidelity is perfect, R² is NOT 1 (scale/shift matter).
    affine = compute_teacher_fidelity(2.0 * teacher + 5.0, teacher)
    assert affine["teacher_fidelity_r2"] < 1.0
    assert affine["teacher_fidelity_spearman"] == pytest.approx(1.0)

    close = compute_teacher_fidelity(teacher + 1e-9, teacher)
    assert close["teacher_fidelity_r2"] == pytest.approx(1.0)

    negative = compute_teacher_fidelity(-teacher, teacher)
    assert negative["teacher_fidelity_r2"] < 0
    assert negative["teacher_fidelity_spearman"] == pytest.approx(-1.0)

    rng = np.random.default_rng(3)
    noise = compute_teacher_fidelity(rng.normal(size=50), teacher)
    assert noise["teacher_fidelity_r2"] < 0.2
    assert abs(noise["teacher_fidelity_spearman"]) < 0.4

    constant = compute_teacher_fidelity(np.ones(50), teacher)
    assert constant["teacher_fidelity_r2"] is None
    assert constant["teacher_fidelity_spearman"] is None


# ---------------------------------------------------------------------------
# Full evaluate_predictions
# ---------------------------------------------------------------------------


def _full_eval_frame(n_players: int = 60, n_games: int = 26) -> pd.DataFrame:
    """Stability-cohort frame with 5-player teams, ranks and win labels."""
    rows = []
    rng = np.random.default_rng(42)
    for g in range(n_games):
        # 10 players per match -> 6 matches per game index, enough for 60 players.
        for p in range(0, n_players, 10):
            match_idx = g * (n_players // 10) + p // 10
            for slot in range(10):
                # Rotate rosters by game index so every player experiences both
                # winning and losing teams (win rate ~0.5, independent of rank).
                pid = (p + slot + g) % n_players
                team = 100 if slot < 5 else 200
                rank = (pid % 10) + 1
                win = 1 if team == 100 else 0
                rows.append(
                    {
                        "match_id": f"T{match_idx:04d}",
                        "player_id": f"P{pid:03d}",
                        "team_id": team,
                        "win": win,
                        "player_rank": rank,
                        "tier": ["Iron", "Bronze", "Silver", "Gold", "Platinum", "Emerald", "Diamond", "Master", "Grandmaster", "Challenger"][rank - 1],
                        "cohort": "stability",
                        "game_start_timestamp": 1_700_000_000 + match_idx * 60,
                        "noise": rng.normal(),
                    }
                )
    return pd.DataFrame(rows)


def test_evaluate_predictions_computes_all_five_metric_groups():
    df = _full_eval_frame()
    # Ensure each player has >=25 games and both parities.
    split = make_stability_eval(df, min_matches=25)
    assert split.summary()["n_players"] >= 40

    # Build model-like scores: rank signal + win signal + noise.
    rng = np.random.default_rng(7)
    score = (
        df["player_rank"] * 4.0
        + (df["win"] - 0.5) * 100.0
        + df["noise"] * 10.0
    )
    win_prob = 1.0 / (1.0 + np.exp(-(score - 55.0) / 18.0))
    teacher = score + rng.normal(0, 4, size=len(df))
    eval_df = df.copy()
    eval_df["score"] = score
    eval_df["win_prob"] = win_prob
    eval_df["teacher_score"] = teacher

    result = evaluate_predictions(
        "unit_model",
        eval_df,
        scores=eval_df["score"],
        win_prob=eval_df["win_prob"],
        teacher_scores=eval_df["teacher_score"],
        stability_split=split,
        stability_min_matches=25,
        n_teammates=4,
        teammate_seed=11,
        eval_seed=11,
    )
    assert isinstance(result, EvaluationResult)
    assert set(result.metrics) == set(ALL_METRICS)
    for group, keys in METRIC_GROUPS.items():
        for key in keys:
            if group == "stability_diagnostics":
                # This synthetic frame has no positions/autofill games; the
                # new diagnostics are optional/None here (dedicated tests cover
                # their values when position + mixed roles are present).
                assert key in result.metrics
            else:
                assert result.metrics[key] is not None, f"{group}/{key} should be computed"
    assert result.metrics["win_roc_auc"] > 0.9
    assert result.metrics["rank_spearman"] > 0.8
    assert result.metrics["teacher_fidelity_r2"] > 0.7
    assert result.metrics["teacher_fidelity_spearman"] > 0.8
    assert result.metrics["split_half_r"] is not None
    assert result.metrics["teammate_corr"] is not None
    assert result.split_half_means is not None
    assert len(result.split_half_means) == split.summary()["n_players"]
    assert result.details["rank"]["n_rank_rows"] == len(df)


def test_evaluate_predictions_student_without_teacher_and_missing_columns():
    df = _full_eval_frame(n_players=20, n_games=3)
    df["score"] = df["noise"] * 10
    df["win_prob"] = 0.5
    result = evaluate_predictions("minimal", df)
    assert set(result.metrics) == set(ALL_METRICS)
    assert result.metrics["teacher_fidelity_r2"] is None
    assert result.metrics["teacher_fidelity_spearman"] is None
    assert "no_teacher" in result.details["fidelity_reason"]

    # Completely minimal frame: only match/player/score, no win/rank/team/cohort.
    minimal = pd.DataFrame(
        {
            "match_id": ["a", "a", "b", "b"],
            "player_id": ["p1", "p2", "p1", "p2"],
            "score": [1.0, 2.0, 3.0, 4.0],
        }
    )
    res = evaluate_predictions("bare", minimal)
    assert set(res.metrics) == set(ALL_METRICS)
    assert all(res.metrics[k] is None for k in ALL_METRICS)
    assert res.details["win_reason"] == "missing_win_column_or_win_prob"

    with pytest.raises(ValueError):
        evaluate_predictions("empty", pd.DataFrame(columns=["score"]))
    dup = minimal.copy()
    dup.index = [0, 0, 1, 1]
    with pytest.raises(ValueError):
        evaluate_predictions("dup_index", dup)
    with pytest.raises(ValueError):
        evaluate_predictions("no_scores", minimal.drop(columns=["score"]))


def test_evaluate_predictions_uses_score_and_win_prob_columns_by_default():
    df = _full_eval_frame(n_players=20, n_games=2)
    df["score"] = df["player_rank"] * 5.0
    df["win_prob"] = np.clip(0.5 + (df["win"] - 0.5) * 0.4, 0.01, 0.99)
    result = evaluate_predictions("cols", df)
    assert result.metrics["win_roc_auc"] == pytest.approx(1.0)
    assert result.metrics["rank_spearman"] == pytest.approx(1.0)
    assert result.metrics["teacher_fidelity_r2"] is None


# ---------------------------------------------------------------------------
# Leaderboard
# ---------------------------------------------------------------------------


def _sample_metrics(auc: float, rank_rho: float) -> dict:
    return {
        "win_roc_auc": auc,
        "win_logloss": 0.6,
        "win_brier": 0.2,
        "rank_spearman": rank_rho,
        "adjacent_tier_auc": 0.7,
        "split_half_r": 0.8,
        "split_half_spearman": 0.8,
        "teammate_corr": 0.05,
        "teacher_fidelity_r2": None,
        "teacher_fidelity_spearman": None,
    }


def test_leaderboard_upsert_replace_sort_and_load(tmp_path):
    path = tmp_path / "reports" / "leaderboard.csv"
    board = update_leaderboard(
        {"model_name": "logreg", "model_type": "logreg", "note": "first", **_sample_metrics(0.70, 0.5)},
        path,
    )
    assert path.exists()
    assert list(board.columns) == LEADERBOARD_COLUMNS
    assert board["model_name"].tolist() == ["logreg"]

    # Add a better model -> sorted first by win_roc_auc.
    board = update_leaderboard(
        {"model_name": "cpi", "model_type": "heuristic", "note": "benchmark", **_sample_metrics(0.80, 0.7)},
        path,
    )
    assert board["model_name"].tolist() == ["cpi", "logreg"]

    # Re-evaluating logreg replaces its row (no duplicate), new AUC -> becomes first.
    board = update_leaderboard(
        {"model_name": "logreg", "note": "second", "metrics": _sample_metrics(0.90, 0.6)},
        path,
    )
    assert board["model_name"].tolist() == ["logreg", "cpi"]
    assert len(board) == 2
    assert board.loc[board["model_name"] == "logreg", "note"].iloc[0] == "second"
    assert board.loc[board["model_name"] == "logreg", "win_roc_auc"].iloc[0] == pytest.approx(0.90)

    # Model without win AUC is placed last.
    board = update_leaderboard(
        {"model_name": "no_prob", "win_roc_auc": None, "rank_spearman": 0.9}, path
    )
    assert board["model_name"].tolist()[-1] == "no_prob"
    loaded = load_leaderboard(path)
    assert loaded["model_name"].tolist() == board["model_name"].tolist()
    assert np.isnan(loaded.loc[loaded["model_name"] == "no_prob", "win_roc_auc"].iloc[0])
    assert set(ALL_METRICS).issubset(loaded.columns)

    with pytest.raises(ValueError):
        update_leaderboard({"win_roc_auc": 0.5}, path)
    empty = load_leaderboard(tmp_path / "missing.csv")
    assert empty.empty and list(empty.columns) == LEADERBOARD_COLUMNS


def test_validation_harness_evaluate_updates_leaderboard(tmp_path):
    df = _full_eval_frame(n_players=20, n_games=3)
    eval_df = df.copy()
    eval_df["score"] = df["player_rank"] * 10.0 + df["noise"]
    eval_df["win_prob"] = np.clip(0.5 + (df["win"] - 0.5) * 0.4 + df["noise"] * 0.02, 0.01, 0.99)

    harness = ValidationHarness(workspace_root=tmp_path, seed=3)
    result = harness.evaluate(
        "harness_model",
        eval_df,
        eval_df["score"],
        win_prob=eval_df["win_prob"],
        model_type="unit",
        experiment_name="exp_unit",
        note="synthetic check",
        stability_min_matches=5,
        n_teammates=4,
    )
    assert isinstance(result, EvaluationResult)
    board = load_leaderboard(tmp_path / "reports" / "leaderboard.csv")
    assert len(board) == 1
    row = board.iloc[0]
    assert row["model_name"] == "harness_model"
    assert row["experiment_name"] == "exp_unit"
    assert row["win_roc_auc"] == pytest.approx(result.metrics["win_roc_auc"])
    assert row["note"] == "synthetic check"


def test_validation_harness_run_with_tracker_and_no_plots(tmp_path):
    df = _full_eval_frame(n_players=20, n_games=4)
    eval_df = df.copy()
    eval_df["score"] = df["player_rank"] * 10.0 + df["noise"]
    eval_df["win_prob"] = np.clip(0.5 + (df["win"] - 0.5) * 0.4 + df["noise"] * 0.02, 0.01, 0.99)

    tracker = ExperimentTracker(workspace_root=tmp_path)
    harness = ValidationHarness(workspace_root=tmp_path, seed=5, tracker=tracker)
    run = harness.run(
        "run_model",
        eval_df,
        eval_df["score"],
        win_prob=eval_df["win_prob"],
        model_type="unit",
        experiment_name="exp_run",
        note="full harness check",
        config={"a": 1},
        artifacts={"preds.csv": eval_df[["match_id", "score"]]},
        make_plots=False,
        stability_min_matches=5,
        n_teammates=4,
        data_source="unit-test",
    )
    assert run.run_info is not None
    assert run.run_info.run_dir.exists()
    assert (run.run_info.run_dir / "metrics.json").exists()
    assert (run.run_info.run_dir / "report.md").exists()
    assert run.run_info.report_rel.startswith("experiments/")
    board = load_leaderboard(tmp_path / "reports" / "leaderboard.csv")
    assert board.iloc[0]["run_id"] == run.run_id
    assert board.iloc[0]["report_path"] == run.run_info.report_rel
    log_text = (tmp_path / "docs" / "EXPERIMENTS_LOG.md").read_text(encoding="utf-8")
    assert run.run_id in log_text and "full harness check" in log_text
