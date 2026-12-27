#!/usr/bin/env python
"""Data scaling study: LogReg / LightGBM vs n_train_matches on a frozen exam.

Runs each requested train-size step N (only when N <= available train matches)
on the Pinned Eval Set (frozen stratified test + stability_eval) and logs all
runs to reports/leaderboard.csv and docs/EXPERIMENTS_LOG.md.  Benchmark #0 CPI
is evaluated once as a horizontal reference.  Finally saves the 2x2 summary
figure reports/figures/scaling_curves.png.

Usage:
    python run_scaling_study.py --dataset-tag snap_5k
    python run_scaling_study.py --dataset-tag snap_20k --steps 500 1000 2500 5000 10000 14000
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.common import format_metric
from src.config import load_config, set_seed
from src.cpi_heuristic import score_cpi_dataframe
from src.data import data_source_label, ensure_canonical, load_player_match
from src.evaluator import ValidationHarness
from src.features import (
    add_clean_individual_features,
    build_preprocessor,
    prepare_feature_frame,
    select_feature_columns,
    split_feature_types,
)
from src.plotting import plot_scaling_curves
from src.splits import (
    DEFAULT_PINNED_EVAL_PATH,
    DEFAULT_STABILITY_MIN_MATCHES,
    DEFAULT_STABILITY_MIN_PLAYERS,
    DEFAULT_TEST_MATCHES,
    DEFAULT_VAL_MATCHES,
    DEFAULT_MIN_TRAIN_MATCHES,
    assert_pinned_disjoint,
    make_pinned_splits,
    make_pinned_stability_eval,
)
from src.stability import positive_class_proba
from src.tracker import ExperimentTracker

CONFIG_CPI = ROOT / "configs" / "00_cpi_benchmark.yaml"
CONFIG_LOGREG = ROOT / "configs" / "01_baseline_logreg.yaml"
CONFIG_LGBM = ROOT / "configs" / "01_baseline_lgbm.yaml"
LEADERBOARD_PATH = ROOT / "reports" / "leaderboard.csv"
DEFAULT_STEPS: tuple[int, ...] = (500, 1000, 2500, 5000, 10000, 14000)


def _make_estimator(kind: str, params: dict[str, Any], seed: int) -> Any:
    params = copy.deepcopy(params)
    params["random_state"] = int(seed)
    if kind == "logreg":
        params.setdefault("max_iter", 2000)
        if params.get("class_weight") == "none":
            params["class_weight"] = None
        return LogisticRegression(**params)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier  # lazy import

        params.setdefault("verbose", -1)
        return LGBMClassifier(**params)
    raise ValueError(f"Unknown model kind: {kind}")


def _counts(df: pd.DataFrame, split: Any, stability_split: Any) -> dict[str, int]:
    group_col = split.meta.get("group_col", "match_id")
    return {
        "n_train_matches": int(df.iloc[split.train_idx][group_col].nunique()),
        "n_train_rows": int(len(split.train_idx)),
        "n_val_matches": int(df.iloc[split.val_idx][group_col].nunique()),
        "n_test_matches": int(df.iloc[split.test_idx][group_col].nunique()),
        "n_stability_players": int(
            len(stability_split.player_ids) if stability_split is not None else 0
        ),
    }


def _fit_and_predict(
    *,
    df: pd.DataFrame,
    split: Any,
    cfg: dict[str, Any],
    kind: str,
    seed: int,
) -> tuple[Pipeline, pd.DataFrame, pd.Series, list[str]]:
    features_cfg = dict(cfg.get("features") or {})
    target = str(features_cfg.get("target") or "win")
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")
    y = pd.to_numeric(df[target], errors="coerce").astype(int)
    declared_cats = list(features_cfg.get("categorical") or [])
    feature_cols = select_feature_columns(
        df,
        feature_cols=features_cfg.get("include"),
        categorical_features=declared_cats,
        target_col=target,
        extra_exclude=features_cfg.get("extra_exclude") or [],
    )
    numeric_features, categorical_features = split_feature_types(
        df, feature_cols, declared_cats
    )
    X = prepare_feature_frame(df, feature_cols, categorical_features)
    scale_numeric = bool(
        features_cfg.get("scale_numeric", kind == "logreg")
    )
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
        scale_numeric=scale_numeric,
        add_missing_indicator=True,
        one_hot_min_frequency=features_cfg.get("one_hot_min_frequency", 30),
    )
    estimator = _make_estimator(kind, dict(cfg.get("model") or {}), seed)
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    train_idx = np.asarray(split.train_idx, dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])

    test_idx = np.asarray(split.test_idx, dtype=int)
    test_prob = positive_class_proba(pipe, X.iloc[test_idx])
    test_pred = df.iloc[test_idx].copy()
    test_pred["score"] = test_prob * 100.0
    test_pred["win_prob"] = test_prob

    # Stability scores: the model never saw pinned stability matches in train.
    stability_idx = np.asarray(split.stability_idx, dtype=int)
    stability_scores = pd.Series(np.nan, index=df.index, dtype=float, name="score")
    if stability_idx.size:
        stab_prob = positive_class_proba(pipe, X.iloc[stability_idx])
        stability_scores.iloc[stability_idx] = stab_prob * 100.0
    stability_scores = stability_scores.astype(float)
    return pipe, test_pred, stability_scores, feature_cols


def _stage25_model_params(kind: str) -> dict[str, Any]:
    """Model hyperparameters matching the Stage 2.5 clean/early experiments."""
    if kind == "logreg":
        return {
            "C": 0.5,
            "class_weight": "balanced",
            "max_iter": 2000,
            "solver": "lbfgs",
        }
    return {
        "n_estimators": 400,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": -1,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "n_jobs": -1,
        "verbose": -1,
    }


def _fit_and_predict_stage25(
    *,
    df: pd.DataFrame,
    split: Any,
    kind: str,
    seed: int,
) -> tuple[Pipeline, pd.DataFrame, pd.Series, list[str]]:
    """Fit a Stage 2.5 early-clean baseline on the requested train subset."""
    enriched = add_clean_individual_features(df)
    target = "win"
    if target not in enriched.columns:
        raise ValueError("Target column 'win' not found in dataset")
    y = pd.to_numeric(enriched[target], errors="coerce").astype(int)
    declared_cats = ["position"]
    feature_cols = select_feature_columns(
        enriched,
        feature_mode="clean_individual_early",
        categorical_features=declared_cats,
        target_col=target,
    )
    numeric_features, categorical_features = split_feature_types(
        enriched, feature_cols, declared_cats
    )
    X = prepare_feature_frame(enriched, feature_cols, categorical_features)
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
        scale_numeric=kind == "logreg",
        add_missing_indicator=True,
        one_hot_min_frequency=30,
    )
    estimator = _make_estimator(kind, _stage25_model_params(kind), seed)
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
    train_idx = np.asarray(split.train_idx, dtype=int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])

    test_idx = np.asarray(split.test_idx, dtype=int)
    test_prob = positive_class_proba(pipe, X.iloc[test_idx])
    test_pred = df.iloc[test_idx].copy()
    test_pred["score"] = test_prob * 100.0
    test_pred["win_prob"] = test_prob

    stability_idx = np.asarray(split.stability_idx, dtype=int)
    stability_scores = pd.Series(np.nan, index=df.index, dtype=float, name="score")
    if stability_idx.size:
        stab_prob = positive_class_proba(pipe, X.iloc[stability_idx])
        stability_scores.iloc[stability_idx] = stab_prob * 100.0
    return pipe, test_pred, stability_scores.astype(float), feature_cols


def _run_stage25_step(
    *,
    df: pd.DataFrame,
    split: Any,
    stability_split: Any,
    kind: str,
    dataset_tag: str,
    seed: int,
    harness: ValidationHarness,
    tracker: ExperimentTracker,
    make_plots: bool = False,
) -> dict[str, Any]:
    family = "stage25_logreg" if kind == "logreg" else "stage25_lightgbm"
    prefix = "stage25_early_logreg" if kind == "logreg" else "stage25_early_lgbm"
    n_train = int(split.meta.get("n_train_matches", 0))
    all_available = int(split.meta.get("n_train_available_matches", n_train))
    step_suffix = f"all_{n_train}" if n_train >= all_available else f"n{n_train}"
    model_name = f"{prefix}_{dataset_tag}_{step_suffix}"
    experiment_name = f"scaling_{dataset_tag}"
    try:
        pipe, test_pred, stability_scores, feature_cols = _fit_and_predict_stage25(
            df=df, split=split, kind=kind, seed=seed
        )
    except ImportError as exc:
        warnings.warn(f"Stage 2.5 model '{kind}' skipped: {exc}")
        return {}

    counts = _counts(df, split, stability_split)
    split_cfg = {}
    if kind == "logreg":
        split_cfg = {
            "group_col": "match_id",
            "target_col": "win",
            "seed": int(seed),
            "stratify": True,
            "rank_col": "player_rank",
        }
    resolved_config = {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "model_type": kind,
        "model_family": family,
        "feature_mode": "clean_individual_early",
        "features": {
            "resolved_columns": feature_cols,
            "excluded_late_features": [
                "turret_dpm",
                "bounties_given",
                "bounties_collected",
                "team_bounties_presence_pct",
            ],
        },
        "model": {"kind": kind, **_stage25_model_params(kind), "random_state": int(seed)},
        "split": {
            **split_cfg,
            "method": "pinned_eval_set",
            "seed": int(seed),
            "summary": split.summary(),
        },
        "dataset_tag": dataset_tag,
        "data": {
            "source": data_source_label(df),
            "path": df.attrs.get("data_path", ""),
            "rows": int(len(df)),
            "matches": int(df["match_id"].nunique()) if "match_id" in df.columns else None,
        },
        "scaling": {
            "dataset_tag": dataset_tag,
            "n_train_matches": counts["n_train_matches"],
            "max_train_matches": split.meta.get("max_train_matches"),
            "train_subsample_applied": split.meta.get("train_subsample_applied"),
            "n_features": len(feature_cols),
        },
        "stability": {
            "prediction_source": "out_of_sample_pinned_stability",
            "pinned_matches": int(split.meta.get("n_stability_matches", 0)),
            "min_matches": 20,
        },
    }
    step_label = "all available train" if n_train >= all_available else f"{n_train} train matches"
    train_idx = np.asarray(split.train_idx, dtype=int)
    run = harness.run(
        model_name=model_name,
        eval_df=test_pred,
        scores=test_pred["score"].to_numpy(dtype=float),
        win_prob=test_pred["win_prob"].to_numpy(dtype=float),
        model_type=kind,
        experiment_name=experiment_name,
        note=(
            f"Stage 2.5 early-clean scaling study ({step_label}) | dataset_tag={dataset_tag}"
        ),
        config=resolved_config,
        tracker=tracker,
        model=pipe,
        artifacts={
            "predictions_test.parquet": test_pred,
            "split_summary.json": split.summary(),
        },
        make_plots=make_plots,
        plot_title=f"Stage 2.5 early-clean {kind} — scaling {step_label}",
        split_seed=int(seed),
        data_source=data_source_label(df),
        dataset_tag=dataset_tag,
        n_train_matches=counts["n_train_matches"],
        n_train_rows=counts["n_train_rows"],
        n_val_matches=counts["n_val_matches"],
        n_test_matches=counts["n_test_matches"],
        n_stability_players=counts["n_stability_players"],
        stability_split=stability_split,
        stability_df=df,
        stability_scores=stability_scores,
        stability_min_matches=20,
        cohort_col="cohort",
        cohort_value="stability",
        stability_time_col="game_start_timestamp",
        n_teammates=4,
        teammate_seed=int(seed),
        rank_col="player_rank",
        tier_col="tier_label",
        train_match_ids=df.iloc[train_idx]["match_id"].astype(str).unique()
        if "match_id" in df.columns
        else None,
        details={
            "model_family": family,
            "stage": "2.5A_early_clean_scaling",
            "dataset_tag": dataset_tag,
            "n_train_matches": counts["n_train_matches"],
            "n_train_rows": counts["n_train_rows"],
            "n_val_matches": counts["n_val_matches"],
            "n_test_matches": counts["n_test_matches"],
            "n_stability_players": counts["n_stability_players"],
            "n_features": len(feature_cols),
            "step_label": step_label,
        },
    )
    m = run.result.metrics
    print(
        f"[{model_name}] n_train={counts['n_train_matches']} "
        f"auc={format_metric(m.get('win_roc_auc'))} "
        f"rank_rho={format_metric(m.get('rank_spearman'))} "
        f"sh_r={format_metric(m.get('split_half_r'))} "
        f"mate={format_metric(m.get('teammate_corr'))} "
        f"within_mate={format_metric(m.get('within_tier_teammate_corr'))}"
    )
    return {
        "model_family": family,
        "model_name": model_name,
        "n_train_matches": counts["n_train_matches"],
        "metrics": dict(m),
    }


def _run_cpi_reference(
    *,
    df: pd.DataFrame,
    split: Any,
    stability_split: Any,
    dataset_tag: str,
    seed: int,
    harness: ValidationHarness,
    tracker: ExperimentTracker,
    cfg: dict[str, Any],
    make_plots: bool = False,
) -> dict[str, Any]:
    model_name = str(cfg.get("model_name") or "benchmark_0_cpi_heuristic")
    experiment_name = f"scaling_{dataset_tag}"
    target = "win"
    cpi_scores = score_cpi_dataframe(df)
    cpi_values = cpi_scores.to_numpy(dtype=float)
    valid_cpi = np.isfinite(cpi_values)
    y_all = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float) if target in df.columns else np.full(len(df), np.nan)

    # Platt calibration fitted on TRAIN rows only (same as Benchmark #0).
    win_prob_all = np.full(len(df), np.nan, dtype=float)
    calibrator: LogisticRegression | None = None
    train_idx = np.asarray(split.train_idx, dtype=int)
    x_train = cpi_values[train_idx]
    y_train = y_all[train_idx]
    valid_train = np.isfinite(x_train) & np.isfinite(y_train)
    y_train_bin = (y_train[valid_train] > 0.5).astype(int)
    if valid_train.sum() >= 2 and len(np.unique(y_train_bin)) == 2:
        calibrator = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
        calibrator.fit(x_train[valid_train].reshape(-1, 1), y_train_bin)
        median_fill = float(np.nanmedian(x_train[valid_train]))
        filled = np.where(valid_cpi, cpi_values, median_fill)
        proba = calibrator.predict_proba(filled.reshape(-1, 1))
        classes = list(calibrator.classes_)
        pos = classes.index(1) if 1 in classes else len(classes) - 1
        win_prob_all = np.where(valid_cpi, proba[:, pos], np.nan)

    test_idx = np.asarray(split.test_idx, dtype=int)
    test_pred = df.iloc[test_idx].copy()
    test_pred["score"] = cpi_values[test_idx]
    test_pred["win_prob"] = win_prob_all[test_idx]
    counts = _counts(df, split, stability_split)
    stability_cfg = dict(cfg.get("stability") or {})
    teammate_cfg = dict(cfg.get("teammate") or {})
    split_cfg = dict(cfg.get("split") or {})
    rank_col_cfg = split_cfg.get("rank_col")
    rank_col = rank_col_cfg if rank_col_cfg in df.columns else None

    resolved_config = copy.deepcopy(cfg)
    resolved_config["experiment_name"] = experiment_name
    resolved_config["dataset_tag"] = dataset_tag
    resolved_config["split"] = {
        **split_cfg,
        "seed": int(seed),
        "summary": split.summary(),
    }
    resolved_config["data"] = {
        "source": data_source_label(df),
        "path": df.attrs.get("data_path", ""),
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()) if "match_id" in df.columns else None,
    }
    resolved_config["stability"] = {
        **stability_cfg,
        "prediction_source": "deterministic_heuristic_full_cohort",
        "pinned_matches": int(split.meta.get("n_stability_matches", 0)),
    }
    run = harness.run(
        model_name=model_name,
        eval_df=test_pred,
        scores=test_pred["score"].to_numpy(dtype=float),
        win_prob=test_pred["win_prob"].to_numpy(dtype=float)
        if calibrator is not None
        else None,
        model_type="heuristic_benchmark",
        experiment_name=experiment_name,
        note=(
            f"Scaling study reference Benchmark #0 CPI | dataset_tag={dataset_tag}"
        ),
        config=resolved_config,
        tracker=tracker,
        model=calibrator,
        artifacts={
            "predictions_test.parquet": test_pred,
            "split_summary.json": split.summary(),
        },
        make_plots=make_plots,
        plot_title="Benchmark #0 — CPI v2.0",
        split_seed=int(seed),
        data_source=data_source_label(df),
        dataset_tag=dataset_tag,
        n_train_matches=counts["n_train_matches"],
        n_train_rows=counts["n_train_rows"],
        n_val_matches=counts["n_val_matches"],
        n_test_matches=counts["n_test_matches"],
        n_stability_players=counts["n_stability_players"],
        stability_split=stability_split,
        stability_df=df,
        stability_scores=cpi_scores,
        stability_min_matches=int(stability_cfg.get("min_matches", 20)),
        cohort_col=stability_cfg.get("cohort_col"),
        cohort_value=stability_cfg.get("cohort_value", "stability"),
        stability_time_col=stability_cfg.get("time_col", "game_start_timestamp"),
        n_teammates=int(teammate_cfg.get("n_teammates", 4)),
        teammate_seed=int(teammate_cfg.get("seed", seed)),
        rank_col=rank_col,
        train_match_ids=df.iloc[train_idx]["match_id"].astype(str).unique()
        if "match_id" in df.columns
        else None,
        details={
            "model_family": "cpi",
            "dataset_tag": dataset_tag,
            "n_train_matches": counts["n_train_matches"],
            "n_train_rows": counts["n_train_rows"],
            "n_val_matches": counts["n_val_matches"],
            "n_test_matches": counts["n_test_matches"],
            "n_stability_players": counts["n_stability_players"],
        },
    )
    return {
        "model_family": "cpi",
        "model_name": model_name,
        "n_train_matches": counts["n_train_matches"],
        "metrics": dict(run.result.metrics),
    }


def _run_model_step(
    *,
    df: pd.DataFrame,
    split: Any,
    stability_split: Any,
    cfg: dict[str, Any],
    kind: str,
    dataset_tag: str,
    seed: int,
    harness: ValidationHarness,
    tracker: ExperimentTracker,
    make_plots: bool = False,
) -> dict[str, Any]:
    base_name = str(cfg.get("model_name") or kind)
    prefix = "logreg" if kind == "logreg" else "lightgbm"
    n_train = int(split.meta.get("n_train_matches", 0))
    all_available = int(split.meta.get("n_train_available_matches", n_train))
    if n_train >= all_available:
        step_suffix = f"all_{n_train}"
    else:
        step_suffix = f"n{n_train}"
    model_name = f"{prefix}_{dataset_tag}_{step_suffix}"
    experiment_name = f"scaling_{dataset_tag}"
    try:
        pipe, test_pred, stability_scores, feature_cols = _fit_and_predict(
            df=df, split=split, cfg=cfg, kind=kind, seed=seed
        )
    except ImportError as exc:
        warnings.warn(f"Model '{kind}' skipped: {exc}")
        return {}

    counts = _counts(df, split, stability_split)
    stability_cfg = dict(cfg.get("stability") or {})
    teammate_cfg = dict(cfg.get("teammate") or {})
    split_cfg = dict(cfg.get("split") or {})
    rank_col_cfg = split_cfg.get("rank_col")
    rank_col = rank_col_cfg if rank_col_cfg in df.columns else None
    target = str((cfg.get("features") or {}).get("target") or "win")
    train_idx = np.asarray(split.train_idx, dtype=int)

    resolved_config = copy.deepcopy(cfg)
    resolved_config["model_name"] = model_name
    resolved_config["experiment_name"] = experiment_name
    resolved_config["dataset_tag"] = dataset_tag
    resolved_config["split"] = {
        **split_cfg,
        "seed": int(seed),
        "summary": split.summary(),
    }
    resolved_config["data"] = {
        "source": data_source_label(df),
        "path": df.attrs.get("data_path", ""),
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()) if "match_id" in df.columns else None,
    }
    resolved_config["scaling"] = {
        "dataset_tag": dataset_tag,
        "n_train_matches": counts["n_train_matches"],
        "max_train_matches": split.meta.get("max_train_matches"),
        "train_subsample_applied": split.meta.get("train_subsample_applied"),
        "n_features": len(feature_cols),
    }
    resolved_config["stability"] = {
        **stability_cfg,
        "prediction_source": "out_of_sample_pinned_stability",
        "pinned_matches": int(split.meta.get("n_stability_matches", 0)),
    }
    step_label = "all available train" if n_train >= all_available else f"{n_train} train matches"
    run = harness.run(
        model_name=model_name,
        eval_df=test_pred,
        scores=test_pred["score"].to_numpy(dtype=float),
        win_prob=test_pred["win_prob"].to_numpy(dtype=float),
        model_type=kind,
        experiment_name=experiment_name,
        note=(
            f"Scaling study ({step_label}) | dataset_tag={dataset_tag}"
        ),
        config=resolved_config,
        tracker=tracker,
        model=pipe,
        artifacts={
            "predictions_test.parquet": test_pred,
            "split_summary.json": split.summary(),
        },
        make_plots=make_plots,
        plot_title=f"{base_name} — scaling {step_label}",
        split_seed=int(seed),
        data_source=data_source_label(df),
        dataset_tag=dataset_tag,
        n_train_matches=counts["n_train_matches"],
        n_train_rows=counts["n_train_rows"],
        n_val_matches=counts["n_val_matches"],
        n_test_matches=counts["n_test_matches"],
        n_stability_players=counts["n_stability_players"],
        stability_split=stability_split,
        stability_df=df,
        stability_scores=stability_scores,
        stability_min_matches=int(stability_cfg.get("min_matches", DEFAULT_STABILITY_MIN_MATCHES)),
        cohort_col=stability_cfg.get("cohort_col"),
        cohort_value=stability_cfg.get("cohort_value", "stability"),
        stability_time_col=stability_cfg.get("time_col", "game_start_timestamp"),
        n_teammates=int(teammate_cfg.get("n_teammates", 4)),
        teammate_seed=int(teammate_cfg.get("seed", seed)),
        rank_col=rank_col,
        train_match_ids=df.iloc[train_idx]["match_id"].astype(str).unique()
        if "match_id" in df.columns
        else None,
        details={
            "model_family": kind,
            "dataset_tag": dataset_tag,
            "n_train_matches": counts["n_train_matches"],
            "n_train_rows": counts["n_train_rows"],
            "n_val_matches": counts["n_val_matches"],
            "n_test_matches": counts["n_test_matches"],
            "n_stability_players": counts["n_stability_players"],
            "n_features": len(feature_cols),
            "step_label": step_label,
        },
    )
    m = run.result.metrics
    print(
        f"[{model_name}] n_train={counts['n_train_matches']} "
        f"auc={format_metric(m.get('win_roc_auc'))} "
        f"rank_rho={format_metric(m.get('rank_spearman'))} "
        f"sh_r={format_metric(m.get('split_half_r'))} "
        f"mate={format_metric(m.get('teammate_corr'))}"
    )
    return {
        "model_family": kind,
        "model_name": model_name,
        "n_train_matches": counts["n_train_matches"],
        "metrics": dict(m),
    }


def run_scaling_study(
    df: pd.DataFrame | None = None,
    *,
    data_path: str | Path | None = None,
    dataset_tag: str = "snap",
    steps: Sequence[int] = DEFAULT_STEPS,
    seed: int = 42,
    pinned_path: str | Path | None = None,
    test_matches: int = DEFAULT_TEST_MATCHES,
    val_matches: int = DEFAULT_VAL_MATCHES,
    min_train_matches: int = DEFAULT_MIN_TRAIN_MATCHES,
    stability_min_matches: int = DEFAULT_STABILITY_MIN_MATCHES,
    stability_min_players: int = DEFAULT_STABILITY_MIN_PLAYERS,
    workspace_root: str | Path | None = None,
    leaderboard_path: str | Path | None = None,
    output_figure: str | Path | None = None,
    run_lgbm: bool = True,
    make_plots: bool = False,
    include_stage25: bool = True,
) -> dict[str, Any]:
    """Run the data scaling study and save scaling_curves.png.

    Includes Stage 1 baseline LogReg/LightGBM (auto features), the CPI
    reference, and Stage 2.5 early-clean LogReg/LightGBM models when
    ``include_stage25`` is true.
    """
    set_seed(int(seed))
    workspace = Path(workspace_root).resolve() if workspace_root is not None else ROOT
    if df is None:
        df = load_player_match(data_path)
    else:
        df = ensure_canonical(df)
    df = df.reset_index(drop=True)
    # Preserve metadata on the local frame for reports.
    source_label = data_source_label(df) if "data_path" in df.attrs else "in-memory"

    pinned_file = Path(pinned_path) if pinned_path is not None else DEFAULT_PINNED_EVAL_PATH
    base_split = make_pinned_splits(
        df,
        pinned_path=pinned_file,
        seed=int(seed),
        test_matches=int(test_matches),
        val_matches=int(val_matches),
        min_train_matches=int(min_train_matches),
        stability_min_matches=int(stability_min_matches),
        stability_min_players=int(stability_min_players),
    )
    assert_pinned_disjoint(base_split, df)

    logreg_cfg = load_config(CONFIG_LOGREG)
    lgbm_cfg = load_config(CONFIG_LGBM)
    cpi_cfg = load_config(CONFIG_CPI)
    stability_cfg = dict(logreg_cfg.get("stability") or {})
    cohort_col = stability_cfg.get("cohort_col")
    stability_split = make_pinned_stability_eval(
        df,
        base_split,
        min_matches=int(stability_min_matches),
        cohort_col=cohort_col,
        cohort_value=stability_cfg.get("cohort_value", "stability"),
        player_col=stability_cfg.get("player_col", "player_id"),
        match_col=stability_cfg.get("match_col", "match_id"),
        time_col=stability_cfg.get("time_col", "game_start_timestamp"),
    )

    tracker = ExperimentTracker(workspace_root=workspace)
    harness = ValidationHarness(
        workspace_root=workspace,
        leaderboard_path=leaderboard_path
        if leaderboard_path is not None
        else workspace / "reports" / "leaderboard.csv",
        seed=int(seed),
        data_source=source_label,
        tracker=tracker,
    )

    available_train = int(base_split.meta["n_train_available_matches"])
    executed_sizes: list[int] = []
    requested = [int(s) for s in steps]
    records: list[dict[str, Any]] = []
    skipped_steps: list[int] = []
    for raw_step in requested:
        if raw_step <= 0:
            skipped_steps.append(raw_step)
            continue
        if raw_step > available_train:
            skipped_steps.append(raw_step)
            continue
        if raw_step in executed_sizes:
            continue
        if raw_step == available_train:
            step_split = base_split
        else:
            step_split = make_pinned_splits(
                df,
                pinned_path=pinned_file,
                seed=int(seed),
                test_matches=int(test_matches),
                val_matches=int(val_matches),
                min_train_matches=int(min_train_matches),
                max_train_matches=raw_step,
                stability_min_matches=int(stability_min_matches),
                stability_min_players=int(stability_min_players),
            )
        assert_pinned_disjoint(step_split, df)
        for kind, cfg in (("logreg", logreg_cfg), ("lightgbm", lgbm_cfg)):
            if kind == "lightgbm" and not run_lgbm:
                continue
            rec = _run_model_step(
                df=df,
                split=step_split,
                stability_split=stability_split,
                cfg=cfg,
                kind=kind,
                dataset_tag=dataset_tag,
                seed=int(seed),
                harness=harness,
                tracker=tracker,
                make_plots=make_plots,
            )
            if rec:
                records.append(rec)
        if include_stage25:
            for kind in ("logreg", "lightgbm"):
                if kind == "lightgbm" and not run_lgbm:
                    continue
                rec = _run_stage25_step(
                    df=df,
                    split=step_split,
                    stability_split=stability_split,
                    kind=kind,
                    dataset_tag=dataset_tag,
                    seed=int(seed),
                    harness=harness,
                    tracker=tracker,
                    make_plots=make_plots,
                )
                if rec:
                    records.append(rec)
        executed_sizes.append(raw_step)

    # Always include the "all available train" point when it is beyond the
    # last executed step and not already equal to it.
    if available_train > 0 and (
        not executed_sizes or available_train > max(executed_sizes)
    ):
        for kind, cfg in (("logreg", logreg_cfg), ("lightgbm", lgbm_cfg)):
            if kind == "lightgbm" and not run_lgbm:
                continue
            rec = _run_model_step(
                df=df,
                split=base_split,
                stability_split=stability_split,
                cfg=cfg,
                kind=kind,
                dataset_tag=dataset_tag,
                seed=int(seed),
                harness=harness,
                tracker=tracker,
                make_plots=make_plots,
            )
            if rec:
                records.append(rec)
        if include_stage25:
            for kind in ("logreg", "lightgbm"):
                if kind == "lightgbm" and not run_lgbm:
                    continue
                rec = _run_stage25_step(
                    df=df,
                    split=base_split,
                    stability_split=stability_split,
                    kind=kind,
                    dataset_tag=dataset_tag,
                    seed=int(seed),
                    harness=harness,
                    tracker=tracker,
                    make_plots=make_plots,
                )
                if rec:
                    records.append(rec)
        executed_sizes.append(available_train)

    # Benchmark #0 CPI reference: evaluated once on the same frozen exam.
    cpi_rec = _run_cpi_reference(
        df=df,
        split=base_split,
        stability_split=stability_split,
        dataset_tag=dataset_tag,
        seed=int(seed),
        harness=harness,
        tracker=tracker,
        cfg=cpi_cfg,
        make_plots=False,
    )
    records.append(cpi_rec)

    if output_figure is None:
        output_figure = workspace / "reports" / "figures" / "scaling_curves.png"
    figure_path = plot_scaling_curves(
        records,
        output_figure,
        title=f"Data Scaling Curves — {dataset_tag}",
        dataset_tag=dataset_tag,
    )

    # Optional machine-readable study summary next to reports/.
    try:
        summary_rows = []
        for rec in records:
            row = {
                "dataset_tag": dataset_tag,
                "model_family": rec["model_family"],
                "model_name": rec["model_name"],
                "n_train_matches": rec["n_train_matches"],
            }
            row.update(rec["metrics"])
            summary_rows.append(row)
        reports_dir = workspace / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary_rows).to_csv(
            reports_dir / f"scaling_{dataset_tag}.csv", index=False
        )
    except Exception:  # pragma: no cover - non-critical summary
        pass

    print(
        f"[scaling] dataset_tag={dataset_tag} available_train={available_train} "
        f"executed={executed_sizes} skipped={skipped_steps}"
    )
    print(f"[scaling] figure: {figure_path}")
    return {
        "records": records,
        "figure": str(figure_path),
        "split": base_split,
        "executed_steps": executed_sizes,
        "skipped_steps": skipped_steps,
        "available_train_matches": available_train,
        "cpi": cpi_rec,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-tag", type=str, default="snap")
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=list(DEFAULT_STEPS),
        help="Train match counts to evaluate (default: 500 1000 2500 5000 10000 14000)",
    )
    parser.add_argument("--data", type=str, default=None, help="Path to player_match.parquet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pinned-path", type=str, default=str(DEFAULT_PINNED_EVAL_PATH))
    parser.add_argument("--test-matches", type=int, default=DEFAULT_TEST_MATCHES)
    parser.add_argument("--val-matches", type=int, default=DEFAULT_VAL_MATCHES)
    parser.add_argument("--min-train-matches", type=int, default=DEFAULT_MIN_TRAIN_MATCHES)
    parser.add_argument("--train-matches", type=int, default=None,
                        help="Debug: evaluate only a single max train size")
    parser.add_argument("--workspace-root", type=str, default=None)
    parser.add_argument("--leaderboard", type=str, default=None)
    parser.add_argument("--output-figure", type=str, default=None)
    parser.add_argument("--set-plots", action="store_true", help="Also make per-run standard figures")
    parser.add_argument("--skip-lgbm", action="store_true")
    parser.add_argument(
        "--skip-stage25",
        action="store_true",
        help="Skip Stage 2.5 early-clean logreg/LightGBM scaling curves",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    steps = list(args.steps)
    if args.train_matches is not None:
        steps = [int(args.train_matches)]
    run_scaling_study(
        data_path=args.data,
        dataset_tag=args.dataset_tag,
        steps=steps,
        seed=args.seed,
        pinned_path=args.pinned_path,
        test_matches=args.test_matches,
        val_matches=args.val_matches,
        min_train_matches=args.min_train_matches,
        workspace_root=args.workspace_root,
        leaderboard_path=args.leaderboard,
        output_figure=args.output_figure,
        run_lgbm=not args.skip_lgbm,
        make_plots=args.set_plots,
        include_stage25=not args.skip_stage25,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
