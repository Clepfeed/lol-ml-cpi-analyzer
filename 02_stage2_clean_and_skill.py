#!/usr/bin/env python
"""Stage 2: clean individual features, residual deconfounding, dual-head CPI and Double ML.

Runs on the frozen Pinned Eval Set (``configs/pinned_eval_ids.json`` — read-only,
never recreated) and evaluates every model through the unified ValidationHarness:

* 2A ``stage2_clean_logreg`` / ``stage2_clean_lgbm`` — only ``clean_individual``
  normalized/process features (no team/outcome proxies, no raw final totals, no
  tier labels, no champion one-hot).
* 2B ``stage2_residual_deconfounded`` — key player stats residualised out-of-fold
  against ``[position, allies_gd15, allies_kills_15, duration_seconds]``.
* 2C ``stage2_dual_head_skill_impact`` — calibrated blend of the deconfounded
  Impact Head (2B) and an Execution Skill Head predicting ``tier_numeric`` from
  absolute execution metrics only; alpha chosen on val.
* Manual 5-fold cross-fitted Double ML causal audit for four controllable factors
  -> ``reports/stage2_causal_effects.csv``.
"""

from __future__ import annotations

import argparse
import copy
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
from sklearn.metrics import roc_auc_score

from src.common import format_metric, utc_now_iso, write_json
from src.config import set_seed
from src.data import data_source_label, load_player_match
from src.deconfound import (
    CAUSAL_FACTORS,
    DEFAULT_RESIDUAL_TARGETS,
    DML_CONFOUNDER_COLUMNS,
    OOFResidualizer,
    build_stage2_feature_frame,
    oof_group_regression,
    run_causal_audit,
)
from src.evaluator import (
    ValidationHarness,
    compute_rank_metrics,
    compute_teammate_corr,
    compute_win_metrics,
    load_leaderboard,
)
from src.features import (
    CLEAN_INDIVIDUAL_CATEGORICAL,
    CLEAN_INDIVIDUAL_FEATURES,
    CLEAN_INDIVIDUAL_NUMERIC,
    SKILL_HEAD_CATEGORICAL,
    SKILL_HEAD_FEATURES,
    SKILL_HEAD_NUMERIC,
    assert_no_leaky_columns,
    assert_no_team_or_outcome_proxies,
    build_preprocessor,
    extract_feature_importance,
    prepare_feature_frame,
    resolve_player_rank,
    select_feature_columns,
    split_feature_types,
)
from src.plotting import plot_leaderboard_comparison, plot_top_features
from src.splits import (
    DEFAULT_STABILITY_MIN_MATCHES,
    assert_pinned_disjoint,
    load_pinned_eval_ids,
    make_pinned_splits,
    make_pinned_stability_eval,
)
from src.stability import compute_oof_predictions, positive_class_proba
from src.stage2 import (
    DEFAULT_ALPHA_GRID,
    combine_dual_head,
    fit_standardizer,
    fit_win_calibrator,
    predict_win_prob,
)
from src.tracker import ExperimentTracker

EXPERIMENT_NAME = "02_stage2_clean_and_skill"
PINNED_PATH = ROOT / "configs" / "pinned_eval_ids.json"
LEADERBOARD_PATH = ROOT / "reports" / "leaderboard.csv"
CAUSAL_EFFECTS_PATH = ROOT / "reports" / "stage2_causal_effects.csv"
SUMMARY_PATH = ROOT / "reports" / "stage2_summary.json"
FIGURES_DIR = ROOT / "reports" / "figures" / EXPERIMENT_NAME

SEED = 42
N_OOF_SPLITS = 5


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------


def _make_lgbm_classifier(seed: int, n_estimators: int = 400) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=int(n_estimators),
        learning_rate=0.04,
        num_leaves=15,
        max_depth=-1,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=int(seed),
        verbose=-1,
    )


def _make_lgbm_regressor(seed: int, n_estimators: int = 350) -> Any:
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=int(n_estimators),
        learning_rate=0.04,
        num_leaves=15,
        max_depth=-1,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=int(seed),
        verbose=-1,
    )


def _make_classifier_pipeline(
    kind: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    seed: int,
) -> Pipeline:
    scale_numeric = kind == "logreg"
    prep = build_preprocessor(
        list(numeric_features),
        list(categorical_features),
        scale_numeric=scale_numeric,
        add_missing_indicator=True,
        one_hot_min_frequency=30,
    )
    if kind == "logreg":
        est: Any = LogisticRegression(
            C=0.5,
            class_weight="balanced",
            max_iter=2000,
            solver="lbfgs",
            random_state=int(seed),
        )
    elif kind == "lightgbm":
        est = _make_lgbm_classifier(seed)
    else:
        raise ValueError(f"Unknown classifier kind: {kind}")
    return Pipeline([("preprocess", prep), ("model", est)])


def _make_skill_pipeline(seed: int) -> Pipeline:
    prep = build_preprocessor(
        list(SKILL_HEAD_NUMERIC),
        list(SKILL_HEAD_CATEGORICAL),
        scale_numeric=False,
        add_missing_indicator=True,
        one_hot_min_frequency=30,
    )
    est = _make_lgbm_regressor(seed)
    return Pipeline([("preprocess", prep), ("model", est)])


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _positive_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return positive_class_proba(pipe, X)


def _extract_fi(pipe: Pipeline, model_name: str) -> pd.DataFrame:
    fi = extract_feature_importance(pipe, top_n=None)
    label = fi.attrs.get("importance_label", "feature importance")
    fi.attrs["importance_label"] = f"{model_name} — {label}"
    return fi


def _fi_top(fi: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    top = fi.head(int(top_n)).copy().reset_index(drop=True)
    if hasattr(fi, "attrs"):
        top.attrs.update(dict(fi.attrs))
    return top


def _note_with_data(note: str, df: pd.DataFrame) -> str:
    label = data_source_label(df)
    suffix = f" | data={label}"
    if df.attrs.get("is_demo"):
        suffix += " — SYNTHETIC DEMO, not real results"
    return (note or "").strip() + suffix


def _oof_artifact(
    frame: pd.DataFrame,
    score_oof: pd.Series,
    *,
    win_prob_oof: pd.Series | None = None,
    extras: dict[str, Any] | None = None,
) -> pd.DataFrame:
    columns: dict[str, Any] = {
        "score_oof": np.asarray(score_oof.to_numpy(dtype=float)),
    }
    if win_prob_oof is not None:
        columns["win_prob_oof"] = np.asarray(win_prob_oof.to_numpy(dtype=float))
    for name in ("match_id", "player_id", "cohort"):
        if name in frame.columns:
            columns[name] = frame[name].to_numpy()
    if extras:
        for name, values in extras.items():
            arr = np.asarray(values, dtype=float)
            if len(arr) == len(frame):
                columns[name] = arr
    return pd.DataFrame(columns)


def _residual_artifact(residuals: pd.DataFrame) -> pd.DataFrame:
    frame = residuals.reset_index()
    frame.attrs = {}
    return frame


def _scores_metrics_line(model_name: str, metrics: dict[str, Any]) -> str:
    return (
        f"[{model_name}] "
        f"win_auc={format_metric(metrics.get('win_roc_auc'))} "
        f"logloss={format_metric(metrics.get('win_logloss'))} "
        f"brier={format_metric(metrics.get('win_brier'))} "
        f"rank_rho={format_metric(metrics.get('rank_spearman'))} "
        f"adj_auc={format_metric(metrics.get('adjacent_tier_auc'))} "
        f"sh_r={format_metric(metrics.get('split_half_r'))} "
        f"mate_corr={format_metric(metrics.get('teammate_corr'))}"
    )


def _plot_causal_effects(effects: pd.DataFrame, out_path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        frame = effects.copy()
        labels = [
            f"{row.factor}\n({row.unit})" for row in frame.itertuples(index=False)
        ]
        values = pd.to_numeric(frame["ate_pp"], errors="coerce").to_numpy(dtype=float)
        ci_low = pd.to_numeric(frame["ci_low_pp"], errors="coerce").to_numpy(dtype=float)
        ci_high = pd.to_numeric(frame["ci_high_pp"], errors="coerce").to_numpy(dtype=float)
        y = np.arange(len(frame))
        err_low = np.maximum(values - ci_low, 0.0)
        err_high = np.maximum(ci_high - values, 0.0)
        colors = ["#3B6EF6" if v <= 0 else "#EF4444" for v in values]
        fig, ax = plt.subplots(figsize=(10.5, 5.4))
        ax.barh(y, values, color=colors, alpha=0.85, height=0.58, zorder=3)
        ax.errorbar(
            values,
            y,
            xerr=[err_low, err_high],
            fmt="none",
            ecolor="#172033",
            elinewidth=1.4,
            capsize=4,
            zorder=4,
        )
        ax.axvline(0.0, color="#475569", linestyle="--", linewidth=1.2, zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlabel("Double ML ATE, percentage points of win rate (95% CI)")
        ax.set_title(
            "Stage 2 Double ML causal audit (Robinson residualization, 5-fold GroupKFold)",
            loc="left",
            fontsize=12.5,
            fontweight="bold",
        )
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return out_path
    except Exception as exc:  # pragma: no cover - optional plot
        warnings.warn(f"Causal effects plot skipped: {exc}")
        return None


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def run_experiment(
    *,
    data_path: str | Path | None = None,
    seed: int = SEED,
    make_plots: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    df = load_player_match(data_path)
    if df.attrs.get("is_demo"):
        print("[stage2] WARNING: running on SYNTHETIC DEMO data")

    pinned = load_pinned_eval_ids(PINNED_PATH)
    if pinned is None:
        raise FileNotFoundError(
            f"Frozen pinned eval file not found: {PINNED_PATH}. "
            "Stage 2 must run on the existing frozen Pinned Eval Set."
        )
    split_seed = int(pinned.get("seed", seed))
    target_cfg = dict(pinned.get("targets") or {})
    stability_min_matches = int(
        target_cfg.get("stability_min_matches", DEFAULT_STABILITY_MIN_MATCHES)
    )
    split = make_pinned_splits(
        df,
        pinned_path=PINNED_PATH,
        seed=split_seed,
        write_pinned=False,
    )
    disjoint_summary = assert_pinned_disjoint(split, df, group_col="match_id")
    print(
        "[stage2] pinned split: "
        f"train={split.meta['n_train_matches']}m/{len(split.train_idx)}r, "
        f"val={split.meta['n_val_matches']}m/{len(split.val_idx)}r, "
        f"test={split.meta['n_test_matches']}m/{len(split.test_idx)}r, "
        f"stability={split.meta['n_stability_matches']}m/{len(split.stability_idx)}r"
    )

    # Canonical Stage 2 frame: clean features + context confounders (never in X).
    frame = build_stage2_feature_frame(df)
    if "player_rank" not in frame.columns:
        frame["player_rank"] = resolve_player_rank(frame)
    if "tier_numeric" in frame.columns and pd.to_numeric(
        frame["tier_numeric"], errors="coerce"
    ).notna().any():
        skill_target = pd.to_numeric(frame["tier_numeric"], errors="coerce").astype(float)
    else:
        skill_target = resolve_player_rank(frame).astype(float)
    frame["_skill_target"] = skill_target  # target only, never in X

    stability_split = make_pinned_stability_eval(
        frame,
        split,
        min_matches=stability_min_matches,
        cohort_col="cohort",
        cohort_value="stability",
        player_col="player_id",
        match_col="match_id",
        time_col="game_start_timestamp",
    )

    y_win = pd.to_numeric(frame["win"], errors="coerce").astype(int)
    train_idx = split.train_idx
    val_idx = split.val_idx
    test_idx = split.test_idx
    train_match_ids = frame.iloc[train_idx]["match_id"].astype(str).unique()

    tracker = ExperimentTracker(workspace_root=ROOT)
    harness = ValidationHarness(
        workspace_root=ROOT,
        leaderboard_path=LEADERBOARD_PATH,
        seed=split_seed,
        data_source=data_source_label(df),
        tracker=tracker,
    )
    dataset_tag = "demo" if df.attrs.get("is_demo") else "full"
    split_counts = {
        "n_train_matches": int(frame.iloc[train_idx]["match_id"].nunique()),
        "n_train_rows": int(len(train_idx)),
        "n_val_matches": int(frame.iloc[val_idx]["match_id"].nunique()),
        "n_test_matches": int(frame.iloc[test_idx]["match_id"].nunique()),
        "n_stability_players": int(len(stability_split.player_ids)),
    }

    def _log_run(
        *,
        model_name: str,
        model_type: str,
        model_obj: Any,
        eval_df: pd.DataFrame,
        scores: np.ndarray,
        win_prob: np.ndarray,
        oof_score: pd.Series,
        oof_prob: pd.Series | None,
        feature_importance: pd.DataFrame | None,
        artifacts: dict[str, Any],
        config: dict[str, Any],
        note: str,
        details: dict[str, Any],
        extra_figures: list[Path] | None = None,
    ) -> Any:
        test_pred = eval_df.copy()
        test_pred["score"] = np.asarray(scores, dtype=float)
        test_pred["win_prob"] = np.asarray(win_prob, dtype=float)
        artifacts = dict(artifacts)
        artifacts.setdefault("predictions_test.parquet", test_pred)
        artifacts.setdefault("split_summary.json", split.summary())
        artifacts.setdefault(
            "stability_oof_predictions.parquet",
            _oof_artifact(frame, oof_score, win_prob_oof=oof_prob),
        )
        if feature_importance is not None:
            artifacts.setdefault("feature_importance.csv", feature_importance)
        fi_top = _fi_top(feature_importance, 20) if feature_importance is not None else None
        run = harness.run(
            model_name=model_name,
            eval_df=test_pred,
            scores=test_pred["score"].to_numpy(dtype=float),
            win_prob=test_pred["win_prob"].to_numpy(dtype=float),
            model_type=model_type,
            experiment_name=EXPERIMENT_NAME,
            note=_note_with_data(note, df),
            config=config,
            tracker=tracker,
            model=model_obj,
            artifacts=artifacts,
            extra_figures=extra_figures,
            feature_importance=fi_top,
            make_plots=make_plots,
            plot_title=model_name,
            split_seed=split_seed,
            data_source=data_source_label(df),
            dataset_tag=dataset_tag,
            **split_counts,
            n_teammates=4,
            teammate_seed=int(seed),
            rank_col="player_rank",
            stability_split=stability_split,
            stability_df=frame,
            stability_scores=oof_score,
            stability_min_matches=stability_min_matches,
            cohort_col="cohort",
            cohort_value="stability",
            stability_time_col="game_start_timestamp",
            train_match_ids=train_match_ids,
            details=details,
        )
        print(_scores_metrics_line(model_name, run.result.metrics))
        if run.run_info is not None:
            print(f"[{model_name}] report: {run.run_info.report_rel}")
        return run

    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 2A: clean_individual LogReg + LightGBM
    # ------------------------------------------------------------------
    clean_cols = select_feature_columns(
        frame,
        feature_mode="clean_individual",
        categorical_features=["position"],
    )
    assert_no_leaky_columns(clean_cols)
    assert_no_team_or_outcome_proxies(clean_cols)
    for forbidden in ("tier_label", "tier_numeric", "player_rank", "tier"):
        assert forbidden not in clean_cols, forbidden
    clean_numeric, clean_categorical = split_feature_types(
        frame, clean_cols, list(CLEAN_INDIVIDUAL_CATEGORICAL)
    )
    X_clean = prepare_feature_frame(frame, clean_cols, clean_categorical)
    print(
        f"[stage2] clean_individual features={len(clean_cols)} "
        f"(numeric={len(clean_numeric)}, categorical={clean_categorical})"
    )

    for kind, model_name in (
        ("logreg", "stage2_clean_logreg"),
        ("lightgbm", "stage2_clean_lgbm"),
    ):
        pipe = _make_classifier_pipeline(kind, clean_numeric, clean_categorical, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_clean.iloc[train_idx], y_win.iloc[train_idx])
        test_prob = _positive_proba(pipe, X_clean.iloc[test_idx])
        val_prob = _positive_proba(pipe, X_clean.iloc[val_idx])
        train_prob = _positive_proba(pipe, X_clean.iloc[train_idx])
        train_auc = (
            float(roc_auc_score(y_win.iloc[train_idx], train_prob))
            if y_win.iloc[train_idx].nunique() == 2
            else None
        )
        val_auc = (
            float(roc_auc_score(y_win.iloc[val_idx], val_prob))
            if y_win.iloc[val_idx].nunique() == 2
            else None
        )

        def _factory_clean(fold_idx: int, _kind: str = kind) -> Pipeline:
            return _make_classifier_pipeline(
                _kind, clean_numeric, clean_categorical, seed + int(fold_idx)
            )

        oof_prob = compute_oof_predictions(
            frame,
            feature_cols=clean_cols,
            categorical_features=clean_categorical,
            pipeline_factory=_factory_clean,
            target_col="win",
            group_col="match_id",
            n_splits=N_OOF_SPLITS,
            seed=seed,
            stratify=True,
            rank_col="player_rank",
        )
        oof_score = (oof_prob * 100.0).rename("score")
        fi = _extract_fi(pipe, model_name)
        config = {
            "experiment_name": EXPERIMENT_NAME,
            "model_name": model_name,
            "model_type": kind,
            "feature_mode": "clean_individual",
            "features": {
                "resolved_columns": clean_cols,
                "resolved_numeric": clean_numeric,
                "resolved_categorical": clean_categorical,
                "excluded_proxy_columns_count": True,
                "champion_one_hot": False,
            },
            "model": {
                "kind": kind,
                "random_state": seed,
                "n_estimators": 400 if kind == "lightgbm" else None,
            },
            "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary()},
            "stability": {
                "prediction_source": "out_of_fold_group_kfold",
                "oof_n_splits": int(oof_prob.attrs.get("n_splits", N_OOF_SPLITS)),
                "min_matches": stability_min_matches,
            },
        }
        run = _log_run(
            model_name=model_name,
            model_type=kind,
            model_obj=pipe,
            eval_df=frame.iloc[test_idx],
            scores=test_prob * 100.0,
            win_prob=test_prob,
            oof_score=oof_score,
            oof_prob=oof_prob,
            feature_importance=fi,
            artifacts={
                "validation_metrics.json": {
                    "train_roc_auc": train_auc,
                    "val_roc_auc": val_auc,
                    "n_features": len(clean_cols),
                }
            },
            config=config,
            note="Stage 2A clean_individual features only (no team/outcome proxies, no tier, no champion)",
            details={
                "stage": "2A_clean_individual",
                "n_features": len(clean_cols),
                "n_numeric_features": len(clean_numeric),
                "n_categorical_features": len(clean_categorical),
                "train_roc_auc": train_auc,
                "val_roc_auc": val_auc,
                "stability_prediction_source": "out_of_fold_group_kfold",
                "stability_oof_splits": int(oof_prob.attrs.get("n_splits", N_OOF_SPLITS)),
            },
        )
        results[model_name] = run

    # ------------------------------------------------------------------
    # 2B: Residual deconfounded model
    # ------------------------------------------------------------------
    train_frame = frame.iloc[train_idx]
    residualizer = OOFResidualizer(
        DEFAULT_RESIDUAL_TARGETS,
        n_splits=N_OOF_SPLITS,
        seed=seed,
    )
    train_residuals = residualizer.fit_transform(train_frame, group_col="match_id")
    resid_cols = [residualizer.residual_name(t) for t in DEFAULT_RESIDUAL_TARGETS]
    resid_full = pd.DataFrame(index=frame.index, columns=resid_cols, dtype=float)
    resid_full.iloc[train_idx] = train_residuals[resid_cols].to_numpy(dtype=float)
    non_train_idx = np.setdiff1d(np.arange(len(frame)), train_idx)
    other_residuals = residualizer.transform(frame.iloc[non_train_idx])
    resid_full.iloc[non_train_idx] = other_residuals[resid_cols].to_numpy(dtype=float)

    frame_resid = frame.copy()
    for column in resid_cols:
        frame_resid[column] = resid_full[column].to_numpy(dtype=float)

    residual_target_set = set(DEFAULT_RESIDUAL_TARGETS)
    model2b_numeric = [
        f"resid_{c}" if c in residual_target_set else c
        for c in CLEAN_INDIVIDUAL_NUMERIC
    ]
    model2b_features = model2b_numeric + ["position"]
    assert_no_leaky_columns(model2b_features)
    assert_no_team_or_outcome_proxies(model2b_features)
    for forbidden in ("tier_label", "tier_numeric", "player_rank", "tier"):
        assert forbidden not in model2b_features, forbidden
    X_resid = prepare_feature_frame(frame_resid, model2b_features, ["position"])

    pipe_2b = _make_classifier_pipeline(
        "lightgbm", model2b_numeric, ["position"], seed
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe_2b.fit(X_resid.iloc[train_idx], y_win.iloc[train_idx])
    test_prob_2b = _positive_proba(pipe_2b, X_resid.iloc[test_idx])
    val_prob_2b = _positive_proba(pipe_2b, X_resid.iloc[val_idx])

    def _factory_2b(fold_idx: int) -> Pipeline:
        return _make_classifier_pipeline(
            "lightgbm", model2b_numeric, ["position"], seed + int(fold_idx)
        )

    oof_prob_2b = compute_oof_predictions(
        frame_resid,
        feature_cols=model2b_features,
        categorical_features=["position"],
        pipeline_factory=_factory_2b,
        target_col="win",
        group_col="match_id",
        n_splits=N_OOF_SPLITS,
        seed=seed,
        stratify=True,
        rank_col="player_rank",
    )
    oof_prob_2b_train = compute_oof_predictions(
        frame_resid.iloc[train_idx],
        feature_cols=model2b_features,
        categorical_features=["position"],
        pipeline_factory=_factory_2b,
        target_col="win",
        group_col="match_id",
        n_splits=N_OOF_SPLITS,
        seed=seed,
        stratify=True,
        rank_col="player_rank",
    )
    oof_score_2b = (oof_prob_2b * 100.0).rename("score")

    residual_summary_rows: list[dict[str, Any]] = []
    for target in DEFAULT_RESIDUAL_TARGETS:
        y_raw = pd.to_numeric(train_frame[target], errors="coerce").to_numpy(dtype=float)
        y_res = train_residuals[residualizer.residual_name(target)].to_numpy(dtype=float)
        mask = np.isfinite(y_raw) & np.isfinite(y_res)
        raw_var = float(np.var(y_raw[mask])) if mask.any() else float("nan")
        res_var = float(np.var(y_res[mask])) if mask.any() else float("nan")
        residual_summary_rows.append(
            {
                "target": target,
                "raw_mean": float(np.mean(y_raw[mask])) if mask.any() else float("nan"),
                "raw_std": float(np.std(y_raw[mask])) if mask.any() else float("nan"),
                "resid_mean": float(np.mean(y_res[mask])) if mask.any() else float("nan"),
                "resid_std": float(np.std(y_res[mask])) if mask.any() else float("nan"),
                "oof_r2": 1.0 - res_var / raw_var
                if np.isfinite(raw_var) and raw_var > 1e-12
                else float("nan"),
            }
        )
    residual_summary = pd.DataFrame(residual_summary_rows)
    print("[stage2B] residualization summary:")
    print(residual_summary.to_string(index=False))

    fi_2b = _extract_fi(pipe_2b, "stage2_residual_deconfounded")
    config_2b = {
        "experiment_name": EXPERIMENT_NAME,
        "model_name": "stage2_residual_deconfounded",
        "model_type": "lightgbm",
        "feature_mode": "clean_individual + OOF residual deconfounding",
        "residualizer": {
            "target_columns": list(DEFAULT_RESIDUAL_TARGETS),
            "confounders": [
                "position",
                "allies_gd15",
                "allies_kills_15",
                "duration_seconds",
            ],
            "n_splits": N_OOF_SPLITS,
            "group_col": "match_id",
            "oof_on_train_then_fold_average_predict_val_test": True,
        },
        "features": {
            "resolved_columns": model2b_features,
            "resolved_numeric": model2b_numeric,
            "resolved_categorical": ["position"],
        },
        "model": {"kind": "lightgbm", "random_state": seed, "n_estimators": 400},
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary()},
        "stability": {
            "prediction_source": "out_of_fold_group_kfold",
            "oof_n_splits": int(oof_prob_2b.attrs.get("n_splits", N_OOF_SPLITS)),
            "min_matches": stability_min_matches,
        },
    }
    run_2b = _log_run(
        model_name="stage2_residual_deconfounded",
        model_type="lightgbm",
        model_obj=pipe_2b,
        eval_df=frame.iloc[test_idx],
        scores=test_prob_2b * 100.0,
        win_prob=test_prob_2b,
        oof_score=oof_score_2b,
        oof_prob=oof_prob_2b,
        feature_importance=fi_2b,
        artifacts={
            "residualization_summary.csv": residual_summary,
            "residualization_oof_residuals_train.parquet": _residual_artifact(
                train_residuals
            ),
        },
        config=config_2b,
        note="Stage 2B residual-xG deconfounded: stats residualised OOF vs allies_gd15/allies_kills_15/duration/position",
        details={
            "stage": "2B_residual_deconfounded",
            "n_features": len(model2b_features),
            "residual_targets": list(DEFAULT_RESIDUAL_TARGETS),
            "confounders_used_only_for_residualization": [
                "position",
                "allies_gd15",
                "allies_kills_15",
                "duration_seconds",
            ],
            "residualizer_oof_splits": int(
                train_residuals.attrs.get("n_splits", N_OOF_SPLITS)
            ),
            "residualizer_group_col": "match_id",
            "residualization_oof_r2": {
                row["target"]: float(row["oof_r2"]) for row in residual_summary_rows
            },
            "stability_prediction_source": "out_of_fold_group_kfold",
            "stability_oof_splits": int(oof_prob_2b.attrs.get("n_splits", N_OOF_SPLITS)),
        },
    )
    results["stage2_residual_deconfounded"] = run_2b

    # ------------------------------------------------------------------
    # 2C: Dual Head Skill + Impact
    # ------------------------------------------------------------------
    skill_numeric = list(SKILL_HEAD_NUMERIC)
    skill_categorical = list(SKILL_HEAD_CATEGORICAL)
    skill_features = list(SKILL_HEAD_FEATURES)
    assert_no_leaky_columns(skill_features)
    assert_no_team_or_outcome_proxies(skill_features)
    for forbidden in ("tier_label", "tier_numeric", "player_rank", "tier"):
        assert forbidden not in skill_features, forbidden

    X_skill = prepare_feature_frame(frame, skill_features, skill_categorical)
    pipe_skill = _make_skill_pipeline(seed)
    skill_train_idx = train_idx[np.isfinite(skill_target.iloc[train_idx].to_numpy(dtype=float))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe_skill.fit(X_skill.iloc[skill_train_idx], skill_target.iloc[skill_train_idx])
    skill_val_pred = np.asarray(pipe_skill.predict(X_skill.iloc[val_idx]), dtype=float)
    skill_test_pred = np.asarray(pipe_skill.predict(X_skill.iloc[test_idx]), dtype=float)

    def _skill_factory(fold_idx: int) -> Pipeline:
        return _make_skill_pipeline(seed + int(fold_idx))

    oof_skill_full = oof_group_regression(
        frame,
        feature_cols=skill_features,
        target_col="_skill_target",
        model_factory=_skill_factory,
        categorical_features=skill_categorical,
        group_col="match_id",
        n_splits=N_OOF_SPLITS,
    )
    oof_skill_train = oof_group_regression(
        frame.iloc[train_idx],
        feature_cols=skill_features,
        target_col="_skill_target",
        model_factory=_skill_factory,
        categorical_features=skill_categorical,
        group_col="match_id",
        n_splits=N_OOF_SPLITS,
    )

    # Standardisation stats come from honest train-only OOF head predictions.
    impact_stats = fit_standardizer(oof_prob_2b_train.to_numpy(dtype=float))
    skill_stats = fit_standardizer(oof_skill_train.to_numpy(dtype=float))
    train_score_base = combine_dual_head(
        oof_prob_2b_train.to_numpy(dtype=float),
        oof_skill_train.to_numpy(dtype=float),
        alpha=0.5,
        impact_stats=impact_stats,
        skill_stats=skill_stats,
    )  # shape check only; per-alpha rebuilt below

    y_train = y_win.iloc[train_idx].to_numpy(dtype=int)
    y_val = y_win.iloc[val_idx].to_numpy(dtype=int)
    val_frame_eval = frame.iloc[val_idx].copy()

    alpha_rows: list[dict[str, Any]] = []
    alpha_models: dict[float, Pipeline] = {}
    for alpha in DEFAULT_ALPHA_GRID:
        train_score = combine_dual_head(
            oof_prob_2b_train.to_numpy(dtype=float),
            oof_skill_train.to_numpy(dtype=float),
            alpha=float(alpha),
            impact_stats=impact_stats,
            skill_stats=skill_stats,
        )
        val_score = combine_dual_head(
            val_prob_2b,
            skill_val_pred,
            alpha=float(alpha),
            impact_stats=impact_stats,
            skill_stats=skill_stats,
        )
        calibrator = fit_win_calibrator(train_score, y_train)
        alpha_models[float(alpha)] = calibrator
        val_prob = predict_win_prob(calibrator, val_score)
        val_score_series = pd.Series(val_score, index=val_frame_eval.index, name="score")
        rank_metrics, _ = compute_rank_metrics(
            val_frame_eval, val_score_series, player_col="player_id"
        )
        win_metrics = compute_win_metrics(y_val, val_prob)
        mate_corr, _ = compute_teammate_corr(
            val_frame_eval,
            val_score_series,
            match_col="match_id",
            team_col="team_id",
            n_teammates=4,
            seed=seed,
        )
        alpha_rows.append(
            {
                "alpha_impact": float(alpha),
                "alpha_skill": float(1.0 - float(alpha)),
                "val_win_roc_auc": win_metrics.get("win_roc_auc"),
                "val_win_logloss": win_metrics.get("win_logloss"),
                "val_win_brier": win_metrics.get("win_brier"),
                "val_rank_spearman": rank_metrics.get("rank_spearman"),
                "val_adjacent_tier_auc": rank_metrics.get("adjacent_tier_auc"),
                "val_teammate_corr": mate_corr,
                "val_score_mean": float(np.mean(val_score)),
                "val_score_std": float(np.std(val_score)),
                "val_score_min": float(np.min(val_score)),
                "val_score_max": float(np.max(val_score)),
            }
        )
    alpha_search = pd.DataFrame(alpha_rows)
    print("[stage2C] alpha search on val:")
    print(alpha_search.to_string(index=False))

    def _alpha_key(row: dict[str, Any]) -> tuple[float, float]:
        rank = row.get("val_rank_spearman")
        mate = row.get("val_teammate_corr")
        rank_key = float(rank) if rank is not None and np.isfinite(rank) else -np.inf
        mate_key = -abs(float(mate)) if mate is not None and np.isfinite(mate) else -np.inf
        return rank_key, mate_key

    selected_row = max(alpha_rows, key=_alpha_key)
    selected_alpha = float(selected_row["alpha_impact"])
    calibrator = alpha_models[selected_alpha]

    train_score_final = combine_dual_head(
        oof_prob_2b_train.to_numpy(dtype=float),
        oof_skill_train.to_numpy(dtype=float),
        alpha=selected_alpha,
        impact_stats=impact_stats,
        skill_stats=skill_stats,
    )
    test_score_2c = combine_dual_head(
        test_prob_2b,
        skill_test_pred,
        alpha=selected_alpha,
        impact_stats=impact_stats,
        skill_stats=skill_stats,
    )
    test_prob_2c = predict_win_prob(calibrator, test_score_2c)
    oof_score_2c = pd.Series(
        combine_dual_head(
            oof_prob_2b.to_numpy(dtype=float),
            oof_skill_full.to_numpy(dtype=float),
            alpha=selected_alpha,
            impact_stats=impact_stats,
            skill_stats=skill_stats,
        ),
        index=frame.index,
        dtype="float64",
        name="score",
    )
    oof_prob_2c = pd.Series(
        predict_win_prob(calibrator, oof_score_2c),
        index=frame.index,
        dtype="float64",
        name="oof_win_prob",
    )

    fi_skill = _extract_fi(pipe_skill, "stage2_dual_head_skill_impact_skill_head")
    fi_impact_top = _fi_top(
        _extract_fi(pipe_2b, "stage2_dual_head_skill_impact_impact_head"), 15
    )
    fi_skill_top = _fi_top(fi_skill, 15)

    extra_figs: list[Path] = []
    if make_plots:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        impact_fig = FIGURES_DIR / "stage2_dual_head_impact_head_top15.png"
        skill_fig = FIGURES_DIR / "stage2_dual_head_skill_head_top15.png"
        try:
            plot_top_features(
                fi_impact_top,
                impact_fig,
                top_n=15,
                title="Stage 2C Impact Head — top 15 features (residualized + discipline)",
                value_label=fi_impact_top.attrs.get("importance_label"),
            )
            extra_figs.append(impact_fig)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Impact head features plot skipped: {exc}")
        try:
            plot_top_features(
                fi_skill_top,
                skill_fig,
                top_n=15,
                title="Stage 2C Execution Skill Head — top 15 features (tier_numeric target)",
                value_label=fi_skill_top.attrs.get("importance_label"),
            )
            extra_figs.append(skill_fig)
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Skill head features plot skipped: {exc}")

    config_2c = {
        "experiment_name": EXPERIMENT_NAME,
        "model_name": "stage2_dual_head_skill_impact",
        "model_type": "dual_head_skill_impact",
        "impact_head": {
            "model": "stage2_residual_deconfounded (LightGBM)",
            "features": model2b_features,
        },
        "skill_head": {
            "model": "LightGBMRegressor",
            "target": "tier_numeric (1..10, target only, never in X)",
            "features": skill_features,
        },
        "combination": {
            "alpha_grid": list(DEFAULT_ALPHA_GRID),
            "selected_alpha_impact": selected_alpha,
            "selected_alpha_skill": 1.0 - selected_alpha,
            "selection_metric": "val rank_spearman (tie-break lower |val teammate_corr|)",
            "score_scale": "0..100 centered at ~56 like CPI",
            "win_calibration": "Platt LogisticRegression fitted on train combined score only",
        },
        "stability": {
            "prediction_source": "out_of_fold_group_kfold",
            "oof_n_splits": N_OOF_SPLITS,
            "skill_head_oof": "GroupKFold by match_id",
            "impact_head_oof": "match-grouped OOF",
        },
    }
    run_2c = _log_run(
        model_name="stage2_dual_head_skill_impact",
        model_type="dual_head_skill_impact",
        model_obj={
            "impact_head": pipe_2b,
            "skill_head": pipe_skill,
            "calibrator": calibrator,
            "selected_alpha_impact": selected_alpha,
            "impact_stats": impact_stats,
            "skill_stats": skill_stats,
        },
        eval_df=frame.iloc[test_idx],
        scores=test_score_2c,
        win_prob=test_prob_2c,
        oof_score=oof_score_2c,
        oof_prob=oof_prob_2c,
        feature_importance=None,
        artifacts={
            "alpha_search.csv": alpha_search,
            "impact_head_feature_importance.csv": _extract_fi(
                pipe_2b, "stage2_dual_head_skill_impact_impact_head"
            ),
            "skill_head_feature_importance.csv": fi_skill,
            "impact_head_top15.csv": fi_impact_top,
            "skill_head_top15.csv": fi_skill_top,
            "dual_head_test_components.parquet": pd.DataFrame(
                {
                    "match_id": frame.iloc[test_idx]["match_id"].to_numpy(),
                    "player_id": frame.iloc[test_idx]["player_id"].to_numpy(),
                    "impact_prob": test_prob_2b,
                    "skill_pred_tier": skill_test_pred,
                    "combined_score": test_score_2c,
                    "win_prob": test_prob_2c,
                }
            ),
        },
        config=config_2c,
        note=(
            f"Stage 2C dual-head Skill+Impact: alpha_impact={selected_alpha} chosen on val, "
            "standardized heads -> 0..100 (~56 mean), train-only Platt calibration"
        ),
        details={
            "stage": "2C_dual_head_skill_impact",
            "selected_alpha_impact": selected_alpha,
            "selected_alpha_skill": float(1.0 - selected_alpha),
            "alpha_search": alpha_rows,
            "impact_head_features": model2b_features,
            "skill_head_features": skill_features,
            "impact_stats_train_oof_mean_std": list(impact_stats),
            "skill_stats_train_oof_mean_std": list(skill_stats),
            "test_score_mean": float(np.mean(test_score_2c)),
            "test_score_std": float(np.std(test_score_2c)),
            "test_score_min": float(np.min(test_score_2c)),
            "test_score_max": float(np.max(test_score_2c)),
            "stability_prediction_source": "out_of_fold_group_kfold",
            "stability_oof_splits": N_OOF_SPLITS,
        },
        extra_figures=extra_figs,
    )
    results["stage2_dual_head_skill_impact"] = run_2c

    # ------------------------------------------------------------------
    # Optional EBM (interpret) — skipped cleanly if not installed
    # ------------------------------------------------------------------
    ebm_status = "skipped: interpret is not installed"
    try:
        from interpret.glassbox import ExplainableBoostingClassifier  # type: ignore

        ebm_pipe = Pipeline(
            [
                (
                    "preprocess",
                    build_preprocessor(
                        clean_numeric,
                        clean_categorical,
                        scale_numeric=False,
                        add_missing_indicator=True,
                        one_hot_min_frequency=30,
                    ),
                ),
                (
                    "model",
                    ExplainableBoostingClassifier(
                        random_state=int(seed), interactions=0
                    ),
                ),
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ebm_pipe.fit(X_clean.iloc[train_idx], y_win.iloc[train_idx])
        ebm_test_prob = _positive_proba(ebm_pipe, X_clean.iloc[test_idx])
        oof_prob_ebm = compute_oof_predictions(
            frame,
            feature_cols=clean_cols,
            categorical_features=clean_categorical,
            pipeline_factory=lambda fold_idx: Pipeline(
                [
                    (
                        "preprocess",
                        build_preprocessor(
                            clean_numeric,
                            clean_categorical,
                            scale_numeric=False,
                            add_missing_indicator=True,
                            one_hot_min_frequency=30,
                        ),
                    ),
                    (
                        "model",
                        ExplainableBoostingClassifier(
                            random_state=int(seed) + int(fold_idx), interactions=0
                        ),
                    ),
                ]
            ),
            target_col="win",
            group_col="match_id",
            n_splits=N_OOF_SPLITS,
            seed=seed,
            stratify=True,
            rank_col="player_rank",
        )
        ebm_fi = extract_feature_importance(ebm_pipe, top_n=None)
        run_ebm = _log_run(
            model_name="stage2_clean_ebm",
            model_type="ebm",
            model_obj=ebm_pipe,
            eval_df=frame.iloc[test_idx],
            scores=ebm_test_prob * 100.0,
            win_prob=ebm_test_prob,
            oof_score=(oof_prob_ebm * 100.0).rename("score"),
            oof_prob=oof_prob_ebm,
            feature_importance=ebm_fi,
            artifacts={},
            config={"experiment_name": EXPERIMENT_NAME, "model_name": "stage2_clean_ebm"},
            note="Stage 2 optional EBM on clean_individual features",
            details={"stage": "2A_EBM_optional"},
        )
        results["stage2_clean_ebm"] = run_ebm
        ebm_status = "trained"
    except ImportError:
        ebm_status = "skipped: interpret is not installed"
    except Exception as exc:  # pragma: no cover - optional dependency failures
        ebm_status = f"skipped: {type(exc).__name__}: {exc}"
    print(f"[stage2] EBM: {ebm_status}")

    # ------------------------------------------------------------------
    # Double ML causal audit on pinned train
    # ------------------------------------------------------------------
    print("[stage2] Double ML causal audit (5-fold cross-fitted LightGBM)...")
    causal_effects = run_causal_audit(
        frame.iloc[train_idx].copy(),
        confounder_cols=DML_CONFOUNDER_COLUMNS,
        n_splits=N_OOF_SPLITS,
        seed=seed,
    )
    CAUSAL_EFFECTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    causal_effects.to_csv(CAUSAL_EFFECTS_PATH, index=False, encoding="utf-8")
    print(causal_effects[
        ["factor", "subset", "n_rows", "unit", "ate_pp", "se_pp", "ci_low_pp", "ci_high_pp"]
    ].to_string(index=False))

    # Store causal table into the Dual-Head run artifacts as well.
    if run_2c.run_info is not None:
        # Artifacts were already written; save a copy next to them for discoverability.
        causal_art = run_2c.run_info.run_dir / "artifacts" / "causal_effects.csv"
        causal_effects.to_csv(causal_art, index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # Extra figures + summary JSON
    # ------------------------------------------------------------------
    if make_plots:
        causal_fig = _plot_causal_effects(
            causal_effects, FIGURES_DIR / "stage2_causal_effects.png"
        )
        if causal_fig is not None:
            print(f"[stage2] figure: {causal_fig}")
        try:
            board = load_leaderboard(LEADERBOARD_PATH)
            real = board[
                ~board["data_source"].astype(str).str.contains("SYNTHETIC", case=False, na=False)
            ]
            preferred_experiments = {
                "00_cpi_benchmark",
                "01_baseline_logreg_lgbm",
                EXPERIMENT_NAME,
            }
            preferred = real[real["experiment_name"].isin(preferred_experiments)]
            wanted_order = [
                "benchmark_0_cpi_heuristic",
                "baseline_logreg",
                "baseline_lightgbm",
                "stage2_clean_logreg",
                "stage2_clean_lgbm",
                "stage2_clean_ebm",
                "stage2_residual_deconfounded",
                "stage2_dual_head_skill_impact",
            ]
            rows_cmp = []
            for model_name in wanted_order:
                sub = preferred[preferred["model_name"] == model_name]
                if not sub.empty:
                    rows_cmp.append(sub.iloc[0])
            if rows_cmp:
                comparison = pd.DataFrame(rows_cmp).reset_index(drop=True)
                plot_leaderboard_comparison(
                    comparison,
                    FIGURES_DIR / "leaderboard_comparison_stage2.png",
                    title="Stage 2: CPI vs Stage 1 leaky vs Clean / Residual / Dual-Head",
                    subtitle=(
                        "Pinned Eval Set (1000 test matches / 10 000 rows, 34 stability players). "
                        "Win metrics on test; Split-Half on OOF stability cohort; teammate corr near 0 is honest."
                    ),
                )
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Stage 2 leaderboard comparison plot skipped: {exc}")

    summary_payload = {
        "timestamp": utc_now_iso(),
        "experiment_name": EXPERIMENT_NAME,
        "pinned_eval_path": str(PINNED_PATH.relative_to(ROOT)).replace("\\", "/"),
        "pinned_split_summary": split.summary(),
        "disjoint_check": disjoint_summary,
        "seed": split_seed,
        "selected_alpha_impact": selected_alpha,
        "alpha_search": alpha_rows,
        "ebm_status": ebm_status,
        "causal_effects_path": str(CAUSAL_EFFECTS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "causal_effects": causal_effects.to_dict(orient="records"),
        "residualization_summary": residual_summary_rows,
        "runs": {
            name: {
                "run_id": run.run_id,
                "metrics": dict(run.result.metrics),
                "report_path": run.run_info.report_rel if run.run_info else "",
            }
            for name, run in results.items()
        },
    }
    write_json(SUMMARY_PATH, summary_payload)

    return {
        "results": results,
        "summary": summary_payload,
        "alpha_search": alpha_search,
        "causal_effects": causal_effects,
        "residualization_summary": residual_summary,
        "selected_alpha": selected_alpha,
        "ebm_status": ebm_status,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None, help="Path to player_match.parquet")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    args = parser.parse_args(argv)
    output = run_experiment(
        data_path=args.data,
        seed=args.seed,
        make_plots=not args.no_plots,
    )
    board = load_leaderboard(LEADERBOARD_PATH)
    cols = [
        "model_name",
        "win_roc_auc",
        "win_logloss",
        "win_brier",
        "rank_spearman",
        "adjacent_tier_auc",
        "split_half_r",
        "split_half_spearman",
        "teammate_corr",
    ]
    stage2_names = set(output["results"].keys())
    stage2_board = board[board["model_name"].isin(stage2_names)]
    print("\nStage 2 leaderboard rows:")
    print(stage2_board[[c for c in cols if c in stage2_board.columns]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
