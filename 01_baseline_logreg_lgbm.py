#!/usr/bin/env python
"""Experiment 01: clean LogisticRegression + LightGBM baselines.

- Loads ``configs/01_baseline_logreg.yaml`` and ``configs/01_baseline_lgbm.yaml``
- Uses the strict match-level split from ``src/splits.py`` (shared with CPI)
- Selects only non-leaky features via ``src/features.py``
- Evaluates both models with ``ValidationHarness`` (5 metric groups)
- Generates plots, tracks runs, updates ``reports/leaderboard.csv`` and
  ``docs/EXPERIMENTS_LOG.md``.

Run standalone:
    python 01_baseline_logreg_lgbm.py [--data path/to/player_match.parquet]
"""

from __future__ import annotations

import argparse
import copy
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.common import format_metric
from src.config import load_config, set_seed
from src.data import data_source_label, ensure_canonical, load_player_match
from src.evaluator import (
    ALL_METRICS,
    METRIC_GROUPS,
    METRIC_LABELS,
    HarnessRunResult,
    ValidationHarness,
    load_leaderboard,
)
from src.features import (
    build_preprocessor,
    extract_feature_importance,
    prepare_feature_frame,
    select_feature_columns,
    split_feature_types,
)
from src.plotting import plot_leaderboard_comparison, plot_timeline_template
from src.splits import (
    DEFAULT_STABILITY_MIN_MATCHES,
    GroupSplit,
    MissingCohortError,
    PinnedSplit,
    assert_group_disjoint,
    assert_pinned_disjoint,
    make_group_splits,
    make_pinned_stability_eval,
    make_stability_eval,
)
from src.stability import compute_oof_predictions, positive_class_proba
from src.tracker import ExperimentTracker

EXPERIMENT_NAME = "01_baseline_logreg_lgbm"
CONFIG_LOGREG = ROOT / "configs" / "01_baseline_logreg.yaml"
CONFIG_LGBM = ROOT / "configs" / "01_baseline_lgbm.yaml"
LEADERBOARD_PATH = ROOT / "reports" / "leaderboard.csv"


def _positive_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return positive_class_proba(pipe, X)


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


def _note_with_data(note: str, df: pd.DataFrame) -> str:
    label = data_source_label(df)
    suffix = f" | data={label}"
    if df.attrs.get("is_demo"):
        suffix += " — SYNTHETIC DEMO, not real results"
    return (note or "").strip() + suffix


def _run_single_model(
    *,
    df: pd.DataFrame,
    split: GroupSplit | PinnedSplit,
    cfg: dict[str, Any],
    kind: str,
    seed: int,
    tracker: ExperimentTracker,
    harness: ValidationHarness,
    stability_split: Any,
    stability_cfg: dict[str, Any],
    teammate_cfg: dict[str, Any],
    timeline_path: Path | None,
    make_plots: bool,
) -> HarnessRunResult | None:
    model_name = str(cfg.get("model_name") or kind)
    experiment_name = str(cfg.get("experiment_name") or EXPERIMENT_NAME)
    model_type = str(cfg.get("model_type") or kind)
    features_cfg = dict(cfg.get("features") or {})
    target = str(features_cfg.get("target") or "win")

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")
    y_all = pd.to_numeric(df[target], errors="coerce")
    if y_all.isna().any():
        raise ValueError(f"Target column '{target}' contains missing values")
    y_all = y_all.astype(int)

    # --- anti-leakage feature selection ----------------------------------
    categorical_declared = list(features_cfg.get("categorical") or [])
    feature_cols = select_feature_columns(
        df,
        feature_cols=features_cfg.get("include"),
        categorical_features=categorical_declared,
        target_col=target,
        extra_exclude=features_cfg.get("extra_exclude") or [],
    )
    numeric_features, categorical_features = split_feature_types(
        df, feature_cols, categorical_declared
    )
    X = prepare_feature_frame(df, feature_cols, categorical_features)
    print(
        f"[{model_name}] features={len(feature_cols)} "
        f"(numeric={len(numeric_features)}, categorical={len(categorical_features)})"
    )

    # --- pipeline ---------------------------------------------------------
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
    try:
        estimator = _make_estimator(kind, dict(cfg.get("model") or {}), seed)
    except ImportError as exc:  # e.g. LightGBM not installed
        warnings.warn(f"Model '{kind}' skipped: {exc}")
        print(f"[{model_name}] SKIPPED: {exc}")
        return None
    pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])

    X_train, y_train = X.iloc[split.train_idx], y_all.iloc[split.train_idx]
    X_val, y_val = X.iloc[split.val_idx], y_all.iloc[split.val_idx]
    X_test, y_test = X.iloc[split.test_idx], y_all.iloc[split.test_idx]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_train, y_train)

    # Optional train/val sanity checks (val is NOT used for test metrics).
    train_prob = _positive_proba(pipe, X_train)
    val_prob = _positive_proba(pipe, X_val)
    test_prob = _positive_proba(pipe, X_test)
    train_auc = (
        float(roc_auc_score(y_train, train_prob))
        if len(np.unique(y_train)) == 2
        else None
    )
    val_auc = (
        float(roc_auc_score(y_val, val_prob))
        if len(np.unique(y_val)) == 2
        else None
    )

    # --- test predictions (index = original df index for stability join) --
    test_pred = df.iloc[split.test_idx].copy()
    test_pred["score"] = test_prob * 100.0
    test_pred["win_prob"] = test_prob

    # --- out-of-fold predictions for honest Split-Half stability ----------
    # The stability cohort covers the full timeline of each player, so scoring
    # it with the train/test model would either mix in-sample rows or cover only
    # the 20% test subset.  Instead we produce strict match-grouped OOF scores
    # for every row: a row is always scored by a fold model that never saw its
    # match during training (or preprocessing fitting).
    split_cfg = dict(cfg.get("split") or {})
    group_col = str(split_cfg.get("group_col") or "match_id")
    stability_oof_prob: pd.Series | None = None
    stability_oof_score: pd.Series | None = None
    stability_oof_splits: int | None = None
    stability_source = "unavailable"
    if stability_split is not None and not stability_split.rows.empty:
        n_groups = int(df[group_col].nunique()) if group_col in df.columns else 0
        requested_splits = int(stability_cfg.get("oof_n_splits", 5))
        stability_oof_splits = int(min(max(2, requested_splits), max(2, n_groups)))
        try:
            preprocessor_kwargs = {
                "scale_numeric": scale_numeric,
                "add_missing_indicator": True,
                "one_hot_min_frequency": features_cfg.get("one_hot_min_frequency", 30),
            }

            def _oof_pipeline_factory(fold_idx: int) -> Pipeline:
                fold_seed = int(seed) + int(fold_idx)
                prep = build_preprocessor(
                    numeric_features, categorical_features, **preprocessor_kwargs
                )
                est = _make_estimator(kind, dict(cfg.get("model") or {}), fold_seed)
                return Pipeline([("preprocess", prep), ("model", est)])

            oof_rank_col = split_cfg.get("rank_col")
            if oof_rank_col not in df.columns:
                oof_rank_col = None
            stability_oof_prob = compute_oof_predictions(
                df,
                feature_cols=feature_cols,
                categorical_features=categorical_features,
                pipeline_factory=_oof_pipeline_factory,
                target_col=target,
                group_col=group_col,
                n_splits=stability_oof_splits,
                seed=seed,
                stratify=bool(split_cfg.get("stratify", True)),
                rank_col=oof_rank_col,
            )
            stability_oof_score = (stability_oof_prob * 100.0).rename("score")
            stability_oof_splits = int(stability_oof_prob.attrs.get("n_splits", stability_oof_splits))
            stability_source = "out_of_fold_group_kfold"
            print(
                f"[{model_name}] stability OOF predictions: "
                f"{stability_oof_splits}-fold match-grouped CV (all {len(df)} rows)"
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            warnings.warn(
                f"Out-of-fold stability predictions unavailable for {model_name}: {exc}"
            )
            stability_oof_prob = None
            stability_oof_score = None
            stability_source = "unavailable"

    # --- feature importance (SHAP/EBM-friendly DataFrame) -----------------
    try:
        fi_full = extract_feature_importance(pipe, top_n=None)
        label = fi_full.attrs.get("importance_label", "feature importance")
        fi_full.attrs["importance_label"] = f"{model_name} — {label}"
        fi_top = fi_full.head(20).copy().reset_index(drop=True)
        fi_top.attrs["importance_label"] = fi_full.attrs["importance_label"]
    except Exception as exc:  # pragma: no cover - model without importance
        warnings.warn(f"Feature importance not available for {model_name}: {exc}")
        fi_full = None
        fi_top = None

    # --- resolved config for reproducibility ------------------------------
    resolved_config = copy.deepcopy(cfg)
    resolved_config["split"] = {
        **dict(cfg.get("split") or {}),
        "seed": int(seed),
        "summary": split.summary(),
    }
    resolved_config["features"] = {
        **features_cfg,
        "resolved_columns": feature_cols,
        "resolved_numeric": numeric_features,
        "resolved_categorical": categorical_features,
    }
    resolved_config["data"] = {
        "source": data_source_label(df),
        "path": df.attrs.get("data_path", ""),
        "rows": int(len(df)),
        "matches": int(df["match_id"].nunique()) if "match_id" in df.columns else None,
        "is_demo": bool(df.attrs.get("is_demo", False)),
    }
    resolved_config["validation"] = {
        "n_train": int(len(split.train_idx)),
        "n_val": int(len(split.val_idx)),
        "n_test": int(len(split.test_idx)),
        "train_roc_auc": train_auc,
        "val_roc_auc": val_auc,
    }

    rank_col_cfg = (cfg.get("split") or {}).get("rank_col")
    rank_col = rank_col_cfg if rank_col_cfg in df.columns else None
    if group_col not in df.columns or "match_id" not in df.columns:
        group_col = "match_id"
    dataset_tag = str(cfg.get("dataset_tag") or ("demo" if df.attrs.get("is_demo") else "full"))
    counts = {
        "n_train_matches": int(df.iloc[split.train_idx][group_col].nunique()),
        "n_train_rows": int(len(split.train_idx)),
        "n_val_matches": int(df.iloc[split.val_idx][group_col].nunique()),
        "n_test_matches": int(df.iloc[split.test_idx][group_col].nunique()),
        "n_stability_players": int(len(stability_split.player_ids)) if stability_split is not None else 0,
    }
    artifacts: dict[str, Any] = {
        "predictions_test.parquet": test_pred,
        "split_summary.json": split.summary(),
        "validation_metrics.json": {
            "train_roc_auc": train_auc,
            "val_roc_auc": val_auc,
            "n_train": int(len(split.train_idx)),
            "n_val": int(len(split.val_idx)),
            "n_test": int(len(split.test_idx)),
        },
    }
    if fi_full is not None:
        artifacts["feature_importance.csv"] = fi_full
    if stability_oof_prob is not None and stability_oof_score is not None:
        artifact_cols: dict[str, Any] = {
            "win_prob_oof": stability_oof_prob.to_numpy(dtype=float),
            "score_oof": stability_oof_score.to_numpy(dtype=float),
        }
        for name in ("match_id", "player_id", "cohort"):
            if name in df.columns:
                artifact_cols[name] = df[name].to_numpy()
        artifacts["stability_oof_predictions.parquet"] = pd.DataFrame(artifact_cols)

    resolved_config["stability"] = {
        **stability_cfg,
        "prediction_source": stability_source,
        "oof_n_splits": stability_oof_splits,
    }
    resolved_config["validation"]["stability_prediction_source"] = stability_source
    resolved_config["validation"]["stability_oof_splits"] = stability_oof_splits

    stability_kwargs: dict[str, Any] = {
        "stability_split": stability_split,
        "stability_min_matches": int(stability_cfg.get("min_matches", 25)),
        "cohort_col": stability_cfg.get("cohort_col"),
        "cohort_value": stability_cfg.get("cohort_value", "stability"),
        "stability_time_col": stability_cfg.get("time_col", "game_start_timestamp"),
    }
    if stability_oof_score is not None:
        stability_kwargs["stability_df"] = df
        stability_kwargs["stability_scores"] = stability_oof_score
    else:
        # Do not silently fall back to partial/in-sample stability scores.
        stability_kwargs["stability_split"] = None
    pinned_split = isinstance(split, PinnedSplit) or str(
        (getattr(split, "meta", {}) or {}).get("method") or ""
    ) == "pinned_eval_set"
    if pinned_split and "match_id" in df.columns:
        # Frozen exam: harness verifies that no stability match is in train.
        stability_kwargs["train_match_ids"] = (
            df.iloc[split.train_idx]["match_id"].astype(str).unique()
        )

    run = harness.run(
        model_name=model_name,
        eval_df=test_pred,
        scores=test_pred["score"].to_numpy(dtype=float),
        win_prob=test_pred["win_prob"].to_numpy(dtype=float),
        model_type=model_type,
        experiment_name=experiment_name,
        note=_note_with_data(str(cfg.get("note") or ""), df),
        config=resolved_config,
        tracker=tracker,
        model=pipe,
        artifacts=artifacts,
        extra_figures=[timeline_path] if timeline_path is not None else None,
        feature_importance=fi_top,
        make_plots=make_plots,
        plot_title=model_name,
        split_seed=seed,
        data_source=data_source_label(df),
        dataset_tag=dataset_tag,
        **counts,
        n_teammates=int(teammate_cfg.get("n_teammates", 4)),
        teammate_seed=int(teammate_cfg.get("seed", seed)),
        rank_col=rank_col,
        details={
            "model_family": kind,
            "n_features": len(feature_cols),
            "n_numeric_features": len(numeric_features),
            "n_categorical_features": len(categorical_features),
            "train_roc_auc": train_auc,
            "val_roc_auc": val_auc,
            "stability_prediction_source": stability_source,
            "stability_oof_splits": stability_oof_splits,
        },
        **stability_kwargs,
    )
    m = run.result.metrics
    print(
        f"[{model_name}] "
        f"win_auc={format_metric(m.get('win_roc_auc'))} "
        f"logloss={format_metric(m.get('win_logloss'))} "
        f"brier={format_metric(m.get('win_brier'))} "
        f"rank_rho={format_metric(m.get('rank_spearman'))} "
        f"adj_auc={format_metric(m.get('adjacent_tier_auc'))} "
        f"sh_r={format_metric(m.get('split_half_r'))} "
        f"mate_corr={format_metric(m.get('teammate_corr'))}"
    )
    print(f"[{model_name}] report: {run.run_info.report_path if run.run_info else '—'}")
    return run


def run_experiment(
    df: pd.DataFrame | None = None,
    *,
    split: GroupSplit | PinnedSplit | None = None,
    seed: int | None = None,
    data_path: str | Path | None = None,
    regenerate_demo: bool = False,
    logreg_config_path: str | Path | None = None,
    lgbm_config_path: str | Path | None = None,
    run_lgbm: bool = True,
    tracker: ExperimentTracker | None = None,
    harness: ValidationHarness | None = None,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Run LogisticRegression + LightGBM baseline experiment."""
    logreg_cfg = load_config(logreg_config_path or CONFIG_LOGREG)
    lgbm_cfg = load_config(lgbm_config_path or CONFIG_LGBM)
    split_cfg = dict(logreg_cfg.get("split") or {})
    seed = int(seed if seed is not None else split_cfg.get("seed", 42))
    set_seed(seed)

    if df is None:
        df = load_player_match(data_path, regenerate_demo=regenerate_demo)
    else:
        # Accept raw lol_datataker schema too (puuid/role/champion_name/tier_numeric).
        df = ensure_canonical(df)

    if split is None:
        split = make_group_splits(
            df,
            group_col=split_cfg.get("group_col", "match_id"),
            target_col=split_cfg.get("target_col", "win"),
            test_size=float(split_cfg.get("test_size", 0.2)),
            val_size=float(split_cfg.get("val_size", 0.25)),
            seed=seed,
            stratify=bool(split_cfg.get("stratify", True)),
            rank_col=split_cfg.get("rank_col"),
        )
    pinned_split = isinstance(split, PinnedSplit) or str(
        (getattr(split, "meta", {}) or {}).get("method") or ""
    ) == "pinned_eval_set"
    if pinned_split:
        assert_pinned_disjoint(
            split, df, group_col=split_cfg.get("group_col", "match_id")
        )
    else:
        assert_group_disjoint(
            split, df, group_col=split_cfg.get("group_col", "match_id")
        )

    if harness is None:
        workspace_root = ROOT
        tracker = tracker or ExperimentTracker(workspace_root=workspace_root)
        harness = ValidationHarness(
            workspace_root=workspace_root,
            leaderboard_path=LEADERBOARD_PATH,
            seed=seed,
            data_source=data_source_label(df),
            tracker=tracker,
        )
    else:
        workspace_root = Path(getattr(harness, "root", ROOT))
        tracker = tracker or harness.tracker or ExperimentTracker(workspace_root=workspace_root)

    stability_cfg = dict(logreg_cfg.get("stability") or {})
    teammate_cfg = dict(logreg_cfg.get("teammate") or {})
    stability_min_matches = int(stability_cfg.get("min_matches", 25))
    if pinned_split:
        stability_min_matches = int(
            (split.meta.get("targets") or {}).get(
                "stability_min_matches", DEFAULT_STABILITY_MIN_MATCHES
            )
        )
    stability_cfg["min_matches"] = stability_min_matches
    try:
        if pinned_split:
            stability_split = make_pinned_stability_eval(
                df,
                split,
                min_matches=stability_min_matches,
                cohort_col=stability_cfg.get("cohort_col"),
                cohort_value=stability_cfg.get("cohort_value", "stability"),
                player_col=stability_cfg.get("player_col", "player_id"),
                match_col=stability_cfg.get("match_col", "match_id"),
                time_col=stability_cfg.get("time_col", "game_start_timestamp"),
            )
        else:
            stability_split = make_stability_eval(
                df,
                min_matches=stability_min_matches,
                cohort_col=stability_cfg.get("cohort_col"),
                cohort_value=stability_cfg.get("cohort_value", "stability"),
                player_col=stability_cfg.get("player_col", "player_id"),
                match_col=stability_cfg.get("match_col", "match_id"),
                time_col=stability_cfg.get("time_col", "game_start_timestamp"),
            )
    except (MissingCohortError, KeyError, ValueError) as exc:
        warnings.warn(f"Stability cohort unavailable: {exc}")
        stability_split = None
    if stability_split is not None and stability_split.rows.empty:
        warnings.warn("Stability cohort is empty; split_half metrics will be missing.")

    figure_dir = workspace_root / "reports" / "figures" / EXPERIMENT_NAME
    timeline_path: Path | None = None
    if make_plots:
        timeline_path = plot_timeline_template(figure_dir / "timeline_template.png")

    runs: dict[str, Any] = {}
    runs["logreg"] = _run_single_model(
        df=df,
        split=split,
        cfg=logreg_cfg,
        kind="logreg",
        seed=seed,
        tracker=tracker,
        harness=harness,
        stability_split=stability_split,
        stability_cfg=stability_cfg,
        teammate_cfg=teammate_cfg,
        timeline_path=timeline_path,
        make_plots=make_plots,
    )
    if run_lgbm:
        runs["lightgbm"] = _run_single_model(
            df=df,
            split=split,
            cfg=lgbm_cfg,
            kind="lightgbm",
            seed=seed,
            tracker=tracker,
            harness=harness,
            stability_split=stability_split,
            stability_cfg=stability_cfg,
            teammate_cfg=teammate_cfg,
            timeline_path=timeline_path,
            make_plots=make_plots,
        )

    leaderboard_path = Path(
        getattr(harness, "leaderboard_path", workspace_root / "reports" / "leaderboard.csv")
    )
    if make_plots and leaderboard_path.exists():
        try:
            plot_leaderboard_comparison(
                load_leaderboard(leaderboard_path),
                figure_dir / "leaderboard_comparison.png",
            )
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Leaderboard comparison plot skipped: {exc}")

    return {"runs": runs, "split": split, "figure_dir": figure_dir}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None, help="Path to player_match.parquet")
    parser.add_argument("--seed", type=int, default=None, help="Override split/model seed")
    parser.add_argument("--regenerate-demo", action="store_true", help="Regenerate synthetic demo parquet")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    parser.add_argument("--skip-lgbm", action="store_true", help="Run only LogisticRegression")
    parser.add_argument("--logreg-config", type=str, default=None)
    parser.add_argument("--lgbm-config", type=str, default=None)
    args = parser.parse_args(argv)

    result = run_experiment(
        data_path=args.data,
        seed=args.seed,
        regenerate_demo=args.regenerate_demo,
        logreg_config_path=args.logreg_config,
        lgbm_config_path=args.lgbm_config,
        run_lgbm=not args.skip_lgbm,
        make_plots=not args.no_plots,
    )
    print("\nLeaderboard:")
    board = load_leaderboard(LEADERBOARD_PATH)
    cols = ["model_name", "win_roc_auc", "win_logloss", "win_brier", "rank_spearman", "adjacent_tier_auc", "split_half_r", "split_half_spearman", "teammate_corr", "teacher_fidelity_r2"]
    print(board[[c for c in cols if c in board.columns]].to_string(index=False))
    return 0 if result["runs"].get("logreg") is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
