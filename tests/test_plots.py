"""Smoke tests for all plotting functions (matplotlib Agg)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import plotting


def _assert_png(path):
    assert path.exists()
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 2000


def test_plot_score_distribution(demo_df, tmp_path):
    frame = demo_df.copy()
    rng = np.random.default_rng(0)
    frame["score"] = frame["player_rank"] * 8.0 + rng.normal(0, 3, size=len(frame))
    out = plotting.plot_score_distribution(
        frame, score_col="score", rank_col="player_rank", out_path=tmp_path / "dist.png",
        title="Test distribution",
    )
    _assert_png(out)

    # Tier names via numerical rank work with auto-detection.
    out2 = plotting.plot_score_distribution(
        frame, score_col="score", rank_col=None, out_path=tmp_path / "dist_auto.png"
    )
    _assert_png(out2)

    with pytest.raises(ValueError):
        plotting.plot_score_distribution(frame.drop(columns=["player_rank", "tier"]), out_path=tmp_path / "x.png")


def test_plot_score_distribution_single_tier_and_constant_scores(tmp_path):
    frame = pd.DataFrame(
        {
            "player_rank": [7, 7, 7],
            "score": [55.0, 55.0, 55.0],
        }
    )
    out = plotting.plot_score_distribution(
        frame, score_col="score", rank_col="player_rank", out_path=tmp_path / "one_tier.png"
    )
    _assert_png(out)


def test_plot_calibration_constant_predictions(tmp_path):
    frame = pd.DataFrame({"win": [0, 1, 0, 1, 1], "win_prob": [0.5] * 5})
    out = plotting.plot_calibration_curve(
        frame, y_true="win", y_prob="win_prob", out_path=tmp_path / "const_cal.png"
    )
    _assert_png(out)


def test_plot_calibration_curve(tmp_path):
    rng = np.random.default_rng(1)
    n = 800
    p = rng.beta(2.5, 2.5, size=n)
    y = (rng.random(n) < p).astype(int)
    frame = pd.DataFrame({"win": y, "win_prob": p})
    out = plotting.plot_calibration_curve(
        frame, y_true="win", y_prob="win_prob", out_path=tmp_path / "cal.png", n_bins=8
    )
    _assert_png(out)
    out_arrays = plotting.plot_calibration_curve(
        y_true=y, y_prob=p, out_path=tmp_path / "cal_arrays.png"
    )
    _assert_png(out_arrays)
    with pytest.raises(ValueError):
        plotting.plot_calibration_curve(frame, y_true="win", y_prob="missing", out_path=tmp_path / "x.png")


def test_plot_split_half_scatter(tmp_path):
    rng = np.random.default_rng(2)
    effect = rng.normal(50, 12, size=40)
    means = pd.DataFrame(
        {
            "player_id": [f"p{i}" for i in range(40)],
            "even_score": effect + rng.normal(0, 3, size=40),
            "odd_score": effect + rng.normal(0, 3, size=40),
        }
    )
    out = plotting.plot_split_half_scatter(means, out_path=tmp_path / "split.png")
    _assert_png(out)
    with pytest.raises(ValueError):
        plotting.plot_split_half_scatter(means[["player_id"]], out_path=tmp_path / "bad.png")


def test_plot_leaderboard_comparison_with_missing_teacher(tmp_path):
    board = pd.DataFrame(
        [
            {
                "model_name": "benchmark_0_cpi",
                "win_roc_auc": 0.72,
                "win_logloss": 0.60,
                "win_brier": 0.21,
                "rank_spearman": 0.71,
                "adjacent_tier_auc": 0.60,
                "split_half_r": 0.90,
                "teammate_corr": 0.05,
                "teacher_fidelity_r2": np.nan,
            },
            {
                "model_name": "baseline_logreg",
                "win_roc_auc": 0.78,
                "win_logloss": 0.55,
                "win_brier": 0.19,
                "rank_spearman": 0.45,
                "adjacent_tier_auc": 0.56,
                "split_half_r": 0.40,
                "teammate_corr": 0.22,
                "teacher_fidelity_r2": np.nan,
            },
            {
                "model_name": "student_nn",
                "win_roc_auc": 0.77,
                "win_logloss": 0.56,
                "win_brier": 0.195,
                "rank_spearman": 0.62,
                "adjacent_tier_auc": 0.58,
                "split_half_r": 0.75,
                "teammate_corr": -0.02,
                "teacher_fidelity_r2": 0.84,
            },
        ]
    )
    out = plotting.plot_leaderboard_comparison(board, tmp_path / "leaderboard.png")
    _assert_png(out)
    # CSV path input works too.
    csv_path = tmp_path / "leaderboard.csv"
    board.to_csv(csv_path, index=False)
    out2 = plotting.plot_leaderboard_bars(csv_path, tmp_path / "leaderboard_csv.png")
    _assert_png(out2)
    with pytest.raises(ValueError):
        plotting.plot_leaderboard_comparison(pd.DataFrame(), tmp_path / "empty.png")
    # Single model, all metrics missing (e.g. early smoke test) must still render.
    sparse = pd.DataFrame([{"model_name": "only_model", "win_roc_auc": np.nan}])
    out3 = plotting.plot_leaderboard_comparison(sparse, tmp_path / "sparse.png")
    _assert_png(out3)


def test_plot_top_features_dataframe_and_mapping(tmp_path):
    rng = np.random.default_rng(3)
    n = 30
    fi = pd.DataFrame(
        {
            "feature": [f"feature_{i}" for i in range(n)],
            "importance": np.sort(rng.random(n))[::-1],
            "signed_importance": rng.normal(size=n),
        }
    )
    fi.attrs["importance_label"] = "mean |SHAP|"
    out = plotting.plot_top_features(fi, tmp_path / "top20.png", top_n=20, title="Top features test")
    _assert_png(out)
    mapping = {f"feat_{i}": float(i) for i in range(1, 12)}
    out2 = plotting.plot_top_features(mapping, tmp_path / "top_mapping.png", top_n=10)
    _assert_png(out2)
    with pytest.raises(ValueError):
        plotting.plot_top_features(pd.DataFrame(), tmp_path / "bad.png")


def test_plot_timeline_template_and_events(tmp_path):
    timeline, events = plotting.timeline_template_data()
    assert {"minute", "win_prob"}.issubset(timeline.columns)
    out = plotting.plot_win_probability_timeline(
        timeline,
        out_path=tmp_path / "timeline.png",
        events=events,
        title="Timeline test",
    )
    _assert_png(out)
    # Tuple-style events and empty events.
    out2 = plotting.plot_win_probability_timeline(
        timeline,
        out_path=tmp_path / "timeline_tuples.png",
        events=[(5, "First Blood", "blue"), (20, "Baron")],
    )
    _assert_png(out2)
    out3 = plotting.plot_timeline_template(tmp_path / "template.png")
    _assert_png(out3)
    with pytest.raises(ValueError):
        plotting.plot_win_probability_timeline(pd.DataFrame({"x": [1, 2]}), tmp_path / "bad.png")
