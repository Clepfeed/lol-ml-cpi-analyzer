"""Tests for Stage 2.6+ stability diagnostics in src/evaluator.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.evaluator import (
    compute_split_half_metrics,
    compute_stability_diagnostics,
    evaluate_predictions,
)
from src.splits import make_stability_eval


def _frame(
    n_players: int = 10,
    n_games: int = 24,
    *,
    positions=None,
    wins=None,
    base_ts: int = 1_700_000_000,
) -> pd.DataFrame:
    rows = []
    for p in range(n_players):
        pid = f"p{p:03d}"
        for g in range(n_games):
            rows.append(
                {
                    "match_id": f"m{p:03d}_{g:02d}",
                    "player_id": pid,
                    "game_start_timestamp": base_ts + p * 100_000 + g * 60,
                    "cohort": "stability",
                    "position": (
                        positions(p, g, pid) if callable(positions) else "MID"
                    ),
                    "win": wins(p, g, pid) if callable(wins) else int(g % 2 == 0),
                }
            )
    return pd.DataFrame(rows)


def test_flat_model_has_high_split_half_but_chance_within_player_auc():
    df = _frame(n_players=30, n_games=24, positions=lambda p, g, pid: "MID")
    rng = np.random.default_rng(7)
    player_effect = {
        pid: float(rng.normal(0, 1.0)) for pid in df["player_id"].unique()
    }
    score = pd.Series(
        [
            player_effect[pid] + float(rng.normal(0, 0.01))
            for pid in df["player_id"]
        ],
        index=df.index,
        dtype=float,
    )
    split = make_stability_eval(df, min_matches=20)
    result = evaluate_predictions(
        "flat_by_player",
        df,
        scores=score,
        stability_split=split,
        stability_min_matches=20,
        stability_min_players=10,
    )

    # Model is almost constant within each player, so Split-Half is high.
    assert result.metrics["split_half_r"] > 0.9
    # But within-player win discrimination is chance and score std is tiny.
    assert result.metrics["within_player_win_auc"] == pytest.approx(0.5, abs=0.12)
    assert result.metrics["within_player_on_role_win_auc"] == pytest.approx(
        0.5, abs=0.12
    )
    assert result.metrics["within_player_score_std"] < 0.03
    assert result.metrics["within_player_score_std"] > 0.0
    detail = result.details["stability_diagnostics"]
    assert detail["within_player_win_auc"]["n_players"] == 30
    assert detail["within_player_win_auc"]["n_players_for_within_auc"] == 30
    assert detail["n_players_for_within_auc"] == 30
    assert detail["within_player_score_std"]["n_players"] == 30
    assert detail["within_player_score_std"]["overall_std"] > 0.5
    assert detail["within_player_score_std"]["ratio_mean_to_overall"] < 0.05
    assert detail["metrics"]["within_player_win_auc"] == pytest.approx(
        result.metrics["within_player_win_auc"]
    )
    assert detail["within_player_win_auc"]["median"] == pytest.approx(0.5, abs=0.15)
    # All games are on the main role, so the on-role AUC equals the general one.
    assert detail["within_player_win_auc"]["on_role_n_players"] == 30
    assert result.metrics["within_player_on_role_win_auc"] == pytest.approx(
        result.metrics["within_player_win_auc"]
    )


def test_autofill_filter_and_on_role_split_half_are_computed_on_main_role_only():
    # 4 off-role games (0,1,2,23), 20 main-role games (3..22) per player.
    def positions(p, g, pid):
        return "SUPPORT" if g in (0, 1, 2, 23) else "MID"

    df = _frame(n_players=10, n_games=24, positions=positions)
    rng = np.random.default_rng(19)
    effect = {f"p{p:03d}": float(p * 0.5) for p in range(10)}
    raw_scores = []
    for row in df.itertuples(index=False):
        base = effect[row.player_id]
        if row.position == "MID":
            raw_scores.append(base + float(rng.normal(0, 0.15)))
        else:
            # Noisy autofill games must not affect the on-role split-half.
            raw_scores.append(float(rng.normal(25.0, 20.0)))
    score = pd.Series(raw_scores, index=df.index, dtype=float)
    split = make_stability_eval(df, min_matches=20)

    result, details = compute_stability_diagnostics(
        split,
        score,
        df,
        win_col="win",
        position_col="position",
        on_role_min_matches=16,
    )

    # Dominant role is MID; 4 of 24 games are autofill.
    assert details["autofill"]["dominant_role_counts"] == {"MID": 10}
    assert result["autofill_rate_pct"] == pytest.approx(4.0 / 24.0 * 100.0)
    assert details["autofill"]["n_rows_off_role"] == 40
    assert details["autofill"]["n_rows_on_role"] == 200

    # Expected per-player delta = mean(off-role score) - mean(main-role score),
    # averaged across players.
    expected_deltas = []
    for pid in df["player_id"].unique():
        mask = df["player_id"] == pid
        off = score.loc[mask & (df["position"] == "SUPPORT")]
        main = score.loc[mask & (df["position"] == "MID")]
        expected_deltas.append(float(off.mean() - main.mean()))
    assert result["autofill_score_delta"] == pytest.approx(
        float(np.mean(expected_deltas))
    )
    assert details["autofill"]["n_players_with_both"] == 10

    # On-role chronological Split-Half: only MID games, parity recomputed in
    # chronological order within main-role games (self-consistent with the
    # split's game_order).
    split_rows = split.rows[["row_index", "player_id", "game_order"]].copy()
    split_rows["position"] = df.loc[split_rows["row_index"], "position"].to_numpy()
    split_rows["score"] = score.loc[split_rows["row_index"]].to_numpy()
    on_role = split_rows[split_rows["position"] == "MID"].sort_values(
        ["player_id", "game_order"]
    )
    on_role["seq"] = on_role.groupby("player_id").cumcount()
    on_role["half"] = np.where(on_role["seq"] % 2 == 0, "even", "odd")
    means = (
        on_role.groupby(["player_id", "half"])["score"].mean().unstack("half")
    )
    expected_r = float(stats.pearsonr(means["even"], means["odd"]).statistic)
    expected_rho = float(stats.spearmanr(means["even"], means["odd"]).statistic)
    assert details["on_role_split_half"]["n_players"] == 10
    assert details["on_role_split_half"]["n_on_role_players"] == 10
    assert details["n_on_role_players"] == 10
    assert details["on_role_split_half"]["n_rows_on_role"] == 200
    assert result["on_role_split_half_r"] == pytest.approx(expected_r)
    assert result["on_role_split_half_spearman"] == pytest.approx(expected_rho)
    assert result["on_role_split_half_r"] > 0.9

    # Full split-half sees noisy autofill games; on-role is cleaner.
    full_metrics, _, _ = compute_split_half_metrics(split, score)
    assert full_metrics["split_half_r"] < result["on_role_split_half_r"]


def test_within_player_auc_skips_single_class_and_short_players():
    n_players = 11
    n_games = 24
    df = _frame(n_players=n_players, n_games=n_games)
    # p010 is the short player: keep only 8 games.
    short_pid = "p010"
    keep = ~((df["player_id"] == short_pid) & (df.index % n_games >= 8))
    df = df.loc[keep].reset_index(drop=True)
    df["win"] = df["win"].astype(int)
    # p008 always wins, p009 always loses; others alternate wins/losses.
    df.loc[df["player_id"] == "p008", "win"] = 1
    df.loc[df["player_id"] == "p009", "win"] = 0
    rng = np.random.default_rng(23)
    score = pd.Series(
        df["win"].to_numpy(dtype=float) * 10.0
        + rng.normal(0, 0.5, size=len(df)),
        index=df.index,
        dtype=float,
    )
    split = make_stability_eval(df, min_matches=5)
    result, details = compute_stability_diagnostics(
        split,
        score,
        df,
        win_col="win",
        position_col="position",
    )
    # Only the 8 mixed-win players with >= 10 games are eligible.
    assert details["within_player_win_auc"]["n_players"] == 8
    assert details["within_player_win_auc"]["on_role_n_players"] == 8
    assert result["within_player_win_auc"] > 0.9
    assert result["within_player_on_role_win_auc"] > 0.9
    assert details["within_player_win_auc"]["reason"] is None
    # All 11 players (including single-class/short) still contribute std.
    assert details["within_player_score_std"]["n_players"] == 11
    assert result["within_player_score_std"] is not None

    # Graceful behaviour on missing columns.
    dropped = df.drop(columns=["win", "position"])
    res_missing, det_missing = compute_stability_diagnostics(
        split, score, dropped
    )
    assert res_missing["within_player_win_auc"] is None
    assert res_missing["within_player_on_role_win_auc"] is None
    assert res_missing["autofill_rate_pct"] is None
    assert res_missing["autofill_score_delta"] is None
    assert res_missing["on_role_split_half_r"] is None
    assert res_missing["on_role_split_half_spearman"] is None
    assert det_missing["within_player_win_auc"]["reason"] == "missing_win_column"
    assert det_missing["autofill"]["reason"] == "missing_position_column"
    assert det_missing["on_role_split_half"]["reason"] == "missing_position_column"
    assert res_missing["within_player_score_std"] is not None
