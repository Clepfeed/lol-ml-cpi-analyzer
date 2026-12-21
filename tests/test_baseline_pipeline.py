"""End-to-end smoke test for baseline experiment using raw extractor schema."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import generate_demo_dataset
from src.evaluator import ValidationHarness, load_leaderboard
from src.features import find_leaky_columns
from src.tracker import ExperimentTracker

ML_LAB_ROOT = Path(__file__).resolve().parents[1]


def _load_baseline_module():
    name = "baseline_01_logreg_lgbm_test"
    if name in sys.modules:
        return sys.modules[name]
    path = ML_LAB_ROOT / "01_baseline_logreg_lgbm.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _raw_extractor_frame(n_matches: int = 80) -> pd.DataFrame:
    demo = generate_demo_dataset(
        n_matches=n_matches,
        n_regular_players=100,
        n_stability_players=10,
        min_games_stability=26,
        max_games_stability=28,
        seed=17,
    )
    raw = demo.rename(
        columns={
            "player_id": "puuid",
            "position": "role",
            "champion": "champion_name",
        }
    ).drop(columns=["player_rank", "tier"])
    raw["participant_id"] = np.tile(np.arange(1, 11), len(raw) // 10)
    raw["champion_id"] = 103
    raw["side"] = np.where(raw["team_id"] == 100, "blue", "red")
    raw["tier_numeric"] = demo["player_rank"].astype(int).to_numpy()
    raw["tier_label"] = demo["tier"].astype(str).str.upper().to_numpy()
    raw["seed_tier"] = raw["tier_label"]
    raw["seed_puuid"] = raw["puuid"]
    raw["gold_earned"] = (raw["gpm"] * raw["duration_seconds"] / 60.0).round()
    raw["towers_destroyed"] = 5
    raw["nexus_destroyed"] = 1
    return raw


def test_baseline_uses_raw_extractor_schema_oof_stability_and_no_tier_features(tmp_path):
    raw = _raw_extractor_frame()
    assert "role" in raw.columns and "position" not in raw.columns
    assert "tier_numeric" in raw.columns and "player_rank" not in raw.columns

    tracker = ExperimentTracker(workspace_root=tmp_path)
    harness = ValidationHarness(
        workspace_root=tmp_path,
        leaderboard_path=tmp_path / "reports" / "leaderboard.csv",
        seed=42,
        data_source="unit raw extractor schema",
        tracker=tracker,
    )
    module = _load_baseline_module()
    output = module.run_experiment(
        df=raw,
        seed=42,
        run_lgbm=False,
        tracker=tracker,
        harness=harness,
        make_plots=False,
    )
    run = output["runs"]["logreg"]
    assert run is not None
    assert run.run_info is not None

    run_dir = run.run_info.run_dir
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    resolved = config["features"]["resolved_columns"]
    # Raw extractor role/champion aliases must be adapted and used as features.
    assert "position" in resolved and "champion" in resolved
    assert not find_leaky_columns(resolved)
    for forbidden in (
        "tier",
        "tier_numeric",
        "tier_label",
        "player_rank",
        "seed_tier",
        "seed_puuid",
        "participant_id",
        "champion_id",
        "gold_earned",
        "towers_destroyed",
        "nexus_destroyed",
        "win",
        "lp_gain",
        "kills_at_31",
    ):
        assert forbidden not in resolved, forbidden
    assert config["stability"]["prediction_source"] == "out_of_fold_group_kfold"
    assert int(config["stability"]["oof_n_splits"]) >= 2

    metrics_payload = json.loads(
        (run_dir / "metrics.json").read_text(encoding="utf-8")
    )
    details = metrics_payload["details"]
    assert details["stability_prediction_source"] == "out_of_fold_group_kfold"
    # OOF scores cover the whole stability cohort (not only the 20% test subset).
    assert details["stability"]["n_rows"] == details["stability_summary"]["n_rows"]
    assert details["stability"]["n_players"] == details["stability_summary"]["n_players"]
    assert details["stability"].get("n_rows_missing_index", 0) == 0
    assert metrics_payload["metrics"]["split_half_r"] is not None
    assert (run_dir / "artifacts" / "stability_oof_predictions.parquet").exists()

    board = load_leaderboard(tmp_path / "reports" / "leaderboard.csv")
    assert board["model_name"].tolist() == ["baseline_logreg"]
    log_text = (tmp_path / "docs" / "EXPERIMENTS_LOG.md").read_text(encoding="utf-8")
    assert run.run_id in log_text
