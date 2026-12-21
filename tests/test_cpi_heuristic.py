"""Tests for the copied CPI v2.0 heuristic (Benchmark #0)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cpi_heuristic import (
    ROLE_CONFIG,
    SR_QUEUES,
    attach_cpi_columns,
    calculate_match_cpi,
    score_cpi_dataframe,
)
from src.data import adapt_schema

ML_LAB_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_REPO = ML_LAB_ROOT.parent / "lol-match-analytics"


def _load_dashboard_reference():
    """Load the sibling dashboard CPI module without importing Flask or app secrets.

    Order of preference:
    1. ``lol-match-analytics/dashboard/cpi.py`` — pure calculation module
       (math + pandas only), loaded directly from its file with importlib so
       ``dashboard.app`` (Flask, requests, params/API keys) is never imported.
    2. ``lol-match-analytics/dashboard/app.py`` — legacy fallback for older
       checkouts; may require Flask and is skipped when not importable.

    In a standalone clone without the sibling repository the test skips.
    """
    cpi_path = DASHBOARD_REPO / "dashboard" / "cpi.py"
    if cpi_path.exists():
        spec = importlib.util.spec_from_file_location(
            "_lol_match_analytics_dashboard_cpi", cpi_path
        )
        if spec is None or spec.loader is None:
            pytest.skip(f"cannot create import spec for {cpi_path}")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as exc:  # missing pandas etc.
            pytest.skip(f"dashboard/cpi.py not importable: {exc}")
        if hasattr(module, "calculate_match_cpi"):
            return module

    app_path = DASHBOARD_REPO / "dashboard" / "app.py"
    if app_path.exists():
        dashboard_root = str(app_path.parents[1])
        if dashboard_root not in sys.path:
            sys.path.insert(0, dashboard_root)
        try:
            from dashboard.app import calculate_match_cpi as original_cpi
        except Exception as exc:  # missing Flask/requests or other app deps.
            pytest.skip(f"dashboard/app.py not importable: {exc}")

        class _AppReference:
            calculate_match_cpi = staticmethod(original_cpi)

        return _AppReference

    pytest.skip(f"lol-match-analytics dashboard/cpi.py not present at {DASHBOARD_REPO}")


def _base_row(**overrides):
    row = {
        "duration_seconds": 1800,
        "queue_id": 420,
        "position": "BOTTOM",
        "kills": 5,
        "deaths": 3,
        "assists": 5,
        "kill_participation_pct": 50,
        "cspm": 7.0,
        "gpm": 430,
        "team_damage_pct": 25,
        "team_gold_pct": 24,
        "damage_to_champions": 20000,
        "damage_to_turrets": 5000,
        "damage_taken_pct": 18,
        "damage_self_mitigated": 15000,
        "time_ccing_others": 20,
        "gold_diff_at_15": 0,
        "cs_diff_at_15": 0,
        "level_diff_at_15": 0,
        "support_gold_diff_at_15": 0,
        "jungle_gold_diff_at_15": 0,
        "bottom_gold_diff_at_15": 0,
        "team_gold_diff_at_15": 0,
        "deaths_at_15": 0,
        "deaths_by_enemy_jungler_at_15": 0,
        "first_death_seconds": 900,
        "first_blood_victim": False,
        "gold_unspent_at_death_avg": 300,
        "deaths_before_objective_60s": 0,
        "solo_deaths": 0,
        "isolated_deaths": 0,
        "bounties_given": 0,
        "vision_score": 30,
        "wards_cleared": 5,
        "control_wards_bought": 2,
        "turret_plates_taken": 0,
        "opp_turret_plates_taken": 0,
        "reached_31m": False,
        "first_tower_kill": False,
        "first_tower_assist": False,
    }
    row.update(overrides)
    return row


def test_cpi_basic_and_edge_cases():
    result = calculate_match_cpi(_base_row())
    assert result.get("reason") is None
    assert 10.0 <= result["score"] <= 100.0
    assert set(result["pillars"]) == {
        "L_laning", "E_economy", "C_combat", "D_discipline", "O_objectives"
    }
    # Remake / too short and unsupported queue -> None with reason.
    assert calculate_match_cpi(_base_row(duration_seconds=300)) == {
        "score": None, "reason": "remake_or_too_short"
    }
    assert calculate_match_cpi(_base_row(queue_id=450)) == {
        "score": None, "reason": "not_summoners_rift"
    }
    # All roles are supported.
    for pos in ROLE_CONFIG:
        assert calculate_match_cpi(_base_row(position=pos))["score"] is not None
    assert SR_QUEUES == {400, 420, 430, 440, 490}


def test_score_cpi_dataframe_and_attach_columns(demo_df):
    scores = score_cpi_dataframe(demo_df.head(300))
    assert isinstance(scores, pd.Series)
    assert len(scores) == 300
    assert scores.index.equals(demo_df.head(300).index)
    assert scores.notna().mean() > 0.95
    assert scores.dropna().between(10.0, 100.0).all()
    attached = attach_cpi_columns(demo_df.head(50))
    assert {"cpi", "cpi_reason"}.issubset(attached.columns)
    np.testing.assert_allclose(
        attached["cpi"].to_numpy(dtype=float),
        scores.head(50).to_numpy(dtype=float),
        equal_nan=True,
    )
    empty = score_cpi_dataframe(demo_df.iloc[0:0])
    assert empty.empty and empty.dtype == float


def test_cpi_accepts_extractor_aliases_role_and_duration_sec():
    canonical = _base_row(position="SUPPORT")
    raw_role = _base_row(position="SUPPORT")
    raw_role.pop("position")
    raw_role["role"] = "SUPPORT"
    raw_role["duration_sec"] = raw_role.pop("duration_seconds")
    raw_role["queueId"] = raw_role.pop("queue_id")
    assert calculate_match_cpi(raw_role) == calculate_match_cpi(canonical)
    # role actually selects the role config (not silently defaulting to BOTTOM)
    bottom = _base_row(position="BOTTOM")
    bottom.pop("position")
    bottom["role"] = "BOTTOM"
    assert calculate_match_cpi(bottom) != calculate_match_cpi(raw_role)


def test_cpi_on_adapted_lol_datataker_schema_has_valid_scores(demo_df):
    # Recreate raw lol_datataker/extractor schema names from the demo frame.
    raw = demo_df.head(200).copy()
    raw = raw.rename(
        columns={
            "player_id": "puuid",
            "position": "role",
            "champion": "champion_name",
            "player_rank": "tier_numeric",
        }
    )
    raw["tier_label"] = raw["tier"].astype(str).str.upper()
    raw["participant_id"] = np.tile(np.arange(1, 11), 20)
    raw["champion_id"] = 103
    raw["seed_tier"] = raw["tier_label"]
    raw["seed_puuid"] = raw["puuid"]
    raw["gold_earned"] = raw["gpm"] * raw["duration_seconds"] / 60.0
    raw = raw.drop(columns=["tier", "tier_numeric"])
    raw["tier_numeric"] = demo_df.head(200)["player_rank"].astype(int).to_numpy()
    adapted = adapt_schema(raw)
    assert {"position", "champion", "player_rank", "player_id"}.issubset(adapted.columns)
    assert (adapted["position"] == demo_df.head(200)["position"]).all()
    assert (adapted["champion"] == demo_df.head(200)["champion"]).all()
    assert (adapted["player_rank"] == demo_df.head(200)["player_rank"]).all()

    scores_adapted = score_cpi_dataframe(adapted)
    scores_demo = score_cpi_dataframe(demo_df.head(200))
    assert scores_adapted.notna().mean() > 0.95
    np.testing.assert_allclose(
        scores_adapted.to_numpy(dtype=float),
        scores_demo.to_numpy(dtype=float),
        equal_nan=True,
    )


def test_copied_cpi_matches_dashboard_reference():
    """Parity check against lol-match-analytics/dashboard/cpi.py (or app.py)."""
    reference = _load_dashboard_reference()
    original_cpi = reference.calculate_match_cpi

    if hasattr(reference, "ROLE_CONFIG"):
        assert ROLE_CONFIG == reference.ROLE_CONFIG
    if hasattr(reference, "SR_QUEUES"):
        assert SR_QUEUES == reference.SR_QUEUES

    rows = [
        _base_row(),
        _base_row(position="JUNGLE", kills=8, deaths=1, assists=12, gold_diff_at_15=900),
        _base_row(
            position="SUPPORT", kills=1, deaths=6, assists=14, cspm=1.0, gpm=260,
            team_damage_pct=9, team_gold_pct=16, vision_score=80,
            control_wards_bought=12, wards_cleared=20, reached_31m=True,
            dragons_team_at_31=3, dragons_enemy_at_31=1, barons_team_at_31=1,
            barons_enemy_at_31=0, towers_team_at_31=8, towers_enemy_at_31=2,
            voidgrubs_team_at_31=5, voidgrubs_enemy_at_31=0,
            inhibs_team_at_31=2, inhibs_enemy_at_31=0,
        ),
        _base_row(
            position="MID", kills=10, deaths=0, assists=7, cspm=9.1, gpm=520,
            team_damage_pct=34, team_gold_pct=27, damage_to_champions=45000,
            gold_diff_at_15=1100, cs_diff_at_15=35, level_diff_at_15=2,
            first_tower_kill=True, first_tower_assist=True,
            team_kill_bounties_total=1200, team_bounties_presence_pct=88,
            bounties_collected=700,
        ),
        _base_row(
            position="TOP", kills=1, deaths=8, assists=2, gold_diff_at_15=-1400,
            cs_diff_at_15=-40, deaths_at_15=4, first_death_seconds=90,
            first_blood_victim=True, gold_unspent_at_death_avg=900,
            solo_deaths=3, isolated_deaths=5, deaths_before_objective_60s=2,
            team_gold_diff_at_15=2500,
        ),
        _base_row(duration_seconds=300),
        _base_row(queue_id=450),
    ]
    for row in rows:
        expected = original_cpi(dict(row))
        actual = calculate_match_cpi(dict(row))
        assert actual == expected, f"CPI mismatch for {row.get('position')}: {actual} != {expected}"
