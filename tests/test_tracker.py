"""Unit tests for the lightweight experiment tracker."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.tracker import (
    TABLE_END,
    TABLE_START,
    ExperimentTracker,
)


def _metrics(auc: float) -> dict:
    return {
        "win_roc_auc": auc,
        "win_logloss": 0.55,
        "win_brier": 0.19,
        "rank_spearman": 0.70,
        "adjacent_tier_auc": 0.62,
        "split_half_r": 0.80,
        "split_half_spearman": 0.81,
        "teammate_corr": 0.04,
        "teacher_fidelity_r2": None,
        "teacher_fidelity_spearman": None,
    }


def _make_figure(root: Path, experiment: str = "exp1", name: str = "fig1.png") -> Path:
    path = root / "reports" / "figures" / experiment / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-bytes")
    return path


def test_log_run_creates_experiment_artifacts_and_log_row(tmp_path):
    tracker = ExperimentTracker(workspace_root=tmp_path)
    fig = _make_figure(tmp_path)
    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    run = tracker.log_run(
        "My Model/v2",
        _metrics(0.77),
        experiment_name="exp1",
        note="note with | pipe and кириллица",
        config={"seed": 42, "nested": {"lr": 0.03}},
        figures=[fig],
        model={"weights": [1, 2, 3]},
        artifacts={
            "preds.parquet": frame,
            "importance.csv": frame,
            "meta.json": {"ok": True},
            "dummy.joblib": {"any": "object"},
        },
        model_type="unit",
        data_source="unit-data",
        details={"val_roc_auc": 0.75},
    )

    assert run.run_id
    assert run.run_dir.name == f"{run.run_id}_My_Model_v2"
    assert run.run_dir.parent == tmp_path / "experiments"
    assert run.report_rel == f"experiments/{run.run_dir.name}/report.md"

    for filename in ("config.json", "metrics.json", "figures.json", "report.md", "model.joblib"):
        assert (run.run_dir / filename).exists(), filename
    for filename in ("preds.parquet", "importance.csv", "meta.json", "dummy.joblib"):
        assert (run.run_dir / "artifacts" / filename).exists(), filename

    config = json.loads((run.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["nested"]["lr"] == 0.03
    metrics_payload = json.loads((run.run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_payload["model_name"] == "My Model/v2"
    assert metrics_payload["metrics"]["win_roc_auc"] == pytest.approx(0.77)
    assert metrics_payload["metrics"]["teacher_fidelity_r2"] is None
    assert metrics_payload["details"]["val_roc_auc"] == pytest.approx(0.75)
    assert metrics_payload["model_path"] == "model.joblib"
    assert "preds.parquet" in metrics_payload["artifacts"]

    figures = json.loads((run.run_dir / "figures.json").read_text(encoding="utf-8"))
    assert "fig1" in figures
    resolved = (run.run_dir / figures["fig1"]).resolve()
    assert resolved == fig.resolve()

    report = run.report_path.read_text(encoding="utf-8")
    assert "My Model/v2" in report
    assert "win_roc_auc" in report
    assert "0.7700" in report
    assert "fig1" in report
    assert "note with \\| pipe" in report
    assert "кириллица" in report
    assert "model.joblib" in report

    log_path = tmp_path / "docs" / "EXPERIMENTS_LOG.md"
    assert log_path.exists()
    log_text = log_path.read_text(encoding="utf-8")
    assert TABLE_START in log_text and TABLE_END in log_text
    assert run.run_id in log_text
    assert "note with \\| pipe and кириллица" in log_text
    assert "0.7700" in log_text
    assert f"](../experiments/{run.run_dir.name}/report.md)" in log_text
    # Relative report link from docs resolves to a real file.
    link_target = (log_path.parent / f"../experiments/{run.run_dir.name}/report.md").resolve()
    assert link_target.exists()


def test_log_run_appends_unique_model_rows_and_replaces_same_run_id(tmp_path):
    tracker = ExperimentTracker(workspace_root=tmp_path)
    run_a = tracker.log_run("model_a", _metrics(0.70), experiment_name="e", note="first")
    run_b = tracker.log_run("model_b", _metrics(None), experiment_name="e", note="second")
    log_path = tmp_path / "docs" / "EXPERIMENTS_LOG.md"
    text = log_path.read_text(encoding="utf-8")
    assert run_a.run_id in text and run_b.run_id in text
    data_rows = [
        line for line in text.splitlines()
        if line.startswith("|") and run_a.run_id in line or (line.startswith("|") and run_b.run_id in line)
    ]
    assert len(data_rows) == 2
    # Missing metrics render as em dash, not "None"/"nan".
    row_b = next(line for line in data_rows if run_b.run_id in line)
    assert "—" in row_b
    assert "nan" not in row_b.lower()

    # Same run_id replaces the existing row instead of duplicating.
    tracker.log_run(
        "model_a",
        _metrics(0.88),
        experiment_name="e",
        note="updated",
        run_id=run_a.run_id,
        figures=[],
    )
    text2 = log_path.read_text(encoding="utf-8")
    rows_a = [line for line in text2.splitlines() if line.startswith("|") and run_a.run_id in line]
    assert len(rows_a) == 1
    assert "updated" in rows_a[0] and "0.8800" in rows_a[0]
    assert run_b.run_id in text2


def test_log_run_recreates_missing_log_and_handles_numpy_config(tmp_path):
    tracker = ExperimentTracker(workspace_root=tmp_path)
    log_path = tmp_path / "docs" / "EXPERIMENTS_LOG.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Existing file without markers gets markers appended, preserving content.
    log_path.write_text("# My custom log\n\nSome intro text.\n", encoding="utf-8")

    import numpy as np

    run = tracker.log_run(
        "numpy_model",
        {"win_roc_auc": np.float64(0.66), "win_brier": np.float32(0.21), "rank_spearman": float("nan")},
        config={"seed": np.int64(42), "path": Path("x/y"), "arr": np.array([1, 2])},
        experiment_name="exp_np",
    )
    text = log_path.read_text(encoding="utf-8")
    assert "My custom log" in text and "Some intro text." in text
    assert TABLE_START in text and TABLE_END in text
    assert run.run_id in text
    config = json.loads((run.run_dir / "config.json").read_text(encoding="utf-8"))
    assert config == {"seed": 42, "path": "x/y", "arr": [1, 2]}
    metrics_payload = json.loads((run.run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_payload["metrics"]["win_roc_auc"] == pytest.approx(0.66)
    assert metrics_payload["metrics"]["rank_spearman"] is None
    # metrics.json must be strict JSON (no NaN literals).
    json.loads((run.run_dir / "metrics.json").read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_log_run_without_figures_or_model_ok(tmp_path):
    tracker = ExperimentTracker(workspace_root=tmp_path)
    run = tracker.log_run("plain", _metrics(0.5), config=None, figures=None, model=None, artifacts=None)
    assert (run.run_dir / "metrics.json").exists()
    assert (run.run_dir / "report.md").exists()
    assert not (run.run_dir / "model.joblib").exists()
    assert run.model_path is None
