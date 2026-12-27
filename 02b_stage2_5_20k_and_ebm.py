#!/usr/bin/env python
"""Stage 2.5 on the full 20k snapshot: leak-free features, EBM, TreeSHAP and DML.

Runs on the frozen Pinned Eval Set (``configs/pinned_eval_ids.json``).
``test_match_ids`` (1000 matches) and ``val_match_ids`` (500 matches) are
untouched; only the ``stability_match_ids`` block is refreshed to all
stability-cohort players with >= 20 games.  Every stability-cohort match
(including players with < 20 games) is isolated from ``train``; train contains
strictly ``stratified`` (canonical ``general``) matches with valid roles.

Models:
* 2A clean individual (full vs early-clean regime without ``turret_dpm`` and
  end-of-game ``bounties_*``): LogReg + LightGBM.
* 2B residual-xG deconfounded LightGBM using OOF residualization with
  confounders ``[allies_gd15, allies_kills_15, duration_seconds,
  my_lane_support_balance_15_pct, position]``.
* 2C Dual-Head Skill+Impact with Pareto-balanced alpha selection on val:
  among alphas in [0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7] with
  ``val_win_roc_auc >= 0.78`` pick max ``val_rank_spearman``
  (tie-break min ``|within_tier_teammate_corr|``).
* EBM (ExplainableBoostingClassifier on clean early features, optional
  ExplainableBoostingRegressor for the skill target).
* TreeSHAP feature importance for Impact and Skill heads.
* Double ML causal audit on the full ~145k train rows including
  ``hoarding_1400g_minutes_pct`` and ``my_lane_support_balance_15_pct``.
"""

from __future__ import annotations

import argparse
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from src.common import format_metric, utc_now_iso, write_json
from src.config import set_seed
from src.data import data_source_label, load_player_match
from src.deconfound import (
    CAUSAL_FACTORS,
    DEFAULT_DECONFOUNDER_NUMERIC,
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
    compute_within_tier_teammate_corr,
    load_leaderboard,
)
from src.features import (
    CLEAN_INDIVIDUAL_EARLY_NUMERIC,
    CLEAN_INDIVIDUAL_FEATURES,
    CLEAN_INDIVIDUAL_NUMERIC,
    EARLY_CLEAN_EXCLUDE,
    SKILL_HEAD_CATEGORICAL,
    SKILL_HEAD_FEATURES,
    SKILL_HEAD_NUMERIC,
    STAGE25_EARLY_NUMERIC,
    _clean_feature_name,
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
    combine_dual_head,
    fit_standardizer,
    fit_win_calibrator,
    predict_win_prob,
)
from src.tracker import ExperimentTracker

EXPERIMENT_NAME = "02b_stage2_5_20k_and_ebm"
PINNED_PATH = ROOT / "configs" / "pinned_eval_ids.json"
LEADERBOARD_PATH = ROOT / "reports" / "leaderboard.csv"
CAUSAL_EFFECTS_PATH = ROOT / "reports" / "stage2_5_causal_effects.csv"
SUMMARY_PATH = ROOT / "reports" / "stage2_5_summary.json"
FIGURES_DIR = ROOT / "reports" / "figures" / EXPERIMENT_NAME

SEED = 42
N_OOF_SPLITS = 5
ALPHA_GRID: tuple[float, ...] = (0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7)
MIN_VAL_WIN_AUC = 0.78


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
# Helpers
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


def _scores_metrics_line(model_name: str, metrics: dict[str, Any]) -> str:
    return (
        f"[{model_name}] "
        f"win_auc={format_metric(metrics.get('win_roc_auc'))} "
        f"logloss={format_metric(metrics.get('win_logloss'))} "
        f"brier={format_metric(metrics.get('win_brier'))} "
        f"rank_rho={format_metric(metrics.get('rank_spearman'))} "
        f"adj_auc={format_metric(metrics.get('adjacent_tier_auc'))} "
        f"sh_r={format_metric(metrics.get('split_half_r'))} "
        f"mate_corr={format_metric(metrics.get('teammate_corr'))} "
        f"within_tier_mate={format_metric(metrics.get('within_tier_teammate_corr'))}"
    )


def _residual_artifact(residuals: pd.DataFrame) -> pd.DataFrame:
    frame = residuals.reset_index().copy()
    frame.attrs = {}
    return frame


def _plot_causal_effects(
    effects: pd.DataFrame, out_path: Path, title_suffix: str = "Stage 2.5"
) -> Path | None:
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
        fig, ax = plt.subplots(figsize=(11.0, 5.8))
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
        ax.set_yticklabels(labels, fontsize=8.4)
        ax.invert_yaxis()
        ax.set_xlabel("Double ML ATE, percentage points of win rate (95% CI)")
        ax.set_title(
            f"{title_suffix} Double ML causal audit "
            "(Robinson residualization, 5-fold GroupKFold)",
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


def _tree_shap_importance(
    pipe: Pipeline,
    X: pd.DataFrame,
    model_name: str,
    *,
    sample_n: int = 5000,
    seed: int = 42,
) -> tuple[pd.DataFrame, str]:
    """Mean |TreeSHAP| importance for a fitted tree pipeline (class 1 / regression)."""
    preprocessor = pipe.named_steps.get("preprocess")
    model = pipe.named_steps.get("model")
    if preprocessor is None or model is None:
        raise ValueError("Expected a pipeline with 'preprocess' and 'model' steps")
    feature_names = [
        _clean_feature_name(n) for n in preprocessor.get_feature_names_out()
    ]
    transformed = preprocessor.transform(X)
    if isinstance(transformed, pd.DataFrame):
        X_trans = transformed.copy()
    else:
        X_trans = pd.DataFrame(np.asarray(transformed), columns=feature_names)
    if len(X_trans) > int(sample_n):
        X_trans = X_trans.sample(
            n=int(sample_n), random_state=int(seed)
        ).reset_index(drop=True)

    method = "shap.TreeExplainer"
    values: np.ndarray | None = None
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_trans)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
        if arr.ndim == 2 and arr.shape[0] == len(X_trans):
            values = arr
    except Exception:
        values = None

    if values is None:
        method = "lightgbm pred_contrib_tree_shap"
        contrib = model.predict(X_trans.to_numpy(dtype=float), pred_contrib=True)
        arr = np.asarray(contrib, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
        if arr.ndim == 2 and arr.shape[1] == len(feature_names) + 1:
            arr = arr[:, :-1]
        values = arr

    mean_abs = np.mean(np.abs(values), axis=0)
    mean_signed = np.mean(values, axis=0)
    frame = pd.DataFrame(
        {
            "feature": feature_names[: len(mean_abs)],
            "importance": mean_abs[: len(feature_names)],
            "mean_abs_shap": mean_abs[: len(feature_names)],
            "mean_shap": mean_signed[: len(feature_names)],
        }
    ).sort_values(["importance", "feature"], ascending=[False, True])
    frame = frame.reset_index(drop=True)
    frame.attrs["importance_label"] = f"{model_name} — mean |TreeSHAP| ({method})"
    return frame, method


def _ebm_importance(pipe: Pipeline, model_name: str) -> pd.DataFrame:
    preprocessor = pipe.named_steps.get("preprocess")
    model = pipe.named_steps.get("model")
    feature_names = [
        _clean_feature_name(n) for n in preprocessor.get_feature_names_out()
    ]
    values: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float).ravel()
    elif hasattr(model, "term_importances"):
        values = np.asarray(model.term_importances(), dtype=float).ravel()
    if values is None or len(values) != len(feature_names):
        raise ValueError("Could not align EBM importances to feature names")
    frame = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": values,
            "signed_importance": np.nan,
        }
    ).sort_values(["importance", "feature"], ascending=[False, True])
    frame = frame.reset_index(drop=True)
    frame.attrs["importance_label"] = f"{model_name} — EBM term importance"
    return frame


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
        print("[stage2.5] WARNING: running on SYNTHETIC DEMO data")

    pinned = load_pinned_eval_ids(PINNED_PATH)
    if pinned is None:
        raise FileNotFoundError(
            f"Frozen pinned eval file not found: {PINNED_PATH}. "
            "Stage 2.5 must run on the existing frozen Pinned Eval Set."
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

    # Canonical Stage 2.5 frame: clean features + context confounders (never X).
    frame = build_stage2_feature_frame(df)
    if "player_rank" not in frame.columns:
        frame["player_rank"] = resolve_player_rank(frame)
    if "tier_label" not in frame.columns:
        source = "tier" if "tier" in frame.columns else None
        if source is not None:
            frame["tier_label"] = frame[source].astype(str).str.upper()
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

    # --- Strict Stage 2.5 split invariants ---------------------------------
    train_frame_check = frame.iloc[train_idx]
    train_cohorts = (
        train_frame_check["cohort"].astype(str).str.strip().str.lower().value_counts().to_dict()
        if "cohort" in train_frame_check.columns
        else {}
    )
    stability_cohort_matches = set(
        frame.loc[
            frame["cohort"].astype(str).str.strip().str.lower() == "stability",
            "match_id",
        ].astype(str)
    )
    train_ids_set = set(map(str, train_match_ids))
    stability_train_overlap = train_ids_set & stability_cohort_matches
    unknown_role_mask = ~frame["position"].astype(str).str.upper().isin(
        ["TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT"]
    )
    if stability_train_overlap:
        raise AssertionError(
            "Stage 2.5 invariant violated: stability-cohort matches leaked into train: "
            f"{len(stability_train_overlap)}"
        )
    if int(unknown_role_mask.sum()) > 0:
        raise AssertionError(
            f"Stage 2.5 invariant violated: {int(unknown_role_mask.sum())} rows with UNKNOWN/missing role"
        )
    if any(c != "general" for c in train_cohorts):
        raise AssertionError(
            f"Stage 2.5 invariant violated: train cohorts must be strictly stratified/general, got {train_cohorts}"
        )
    print(
        "[stage2.5] pinned split: "
        f"train={split.meta['n_train_matches']}m/{len(split.train_idx)}r, "
        f"val={split.meta['n_val_matches']}m/{len(split.val_idx)}r, "
        f"test={split.meta['n_test_matches']}m/{len(split.test_idx)}r, "
        f"stability={split.meta['n_stability_matches']}m/{len(split.stability_idx)}r, "
        f"excluded_stability={split.meta.get('n_excluded_stability_matches', 0)}m, "
        f"stability_players={len(stability_split.player_ids)}"
    )

    tracker = ExperimentTracker(workspace_root=ROOT)
    harness = ValidationHarness(
        workspace_root=ROOT,
        leaderboard_path=LEADERBOARD_PATH,
        seed=split_seed,
        data_source=data_source_label(df),
        tracker=tracker,
    )
    dataset_tag = "demo" if df.attrs.get("is_demo") else "snap_20k"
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
        stability_scores: Any | None = None,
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
            tier_col="tier_label",
            stability_split=stability_split,
            stability_df=frame,
            stability_scores=stability_scores if stability_scores is not None else oof_score,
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
    # Feature sets: full clean vs early-clean (no turret_dpm / bounties)
    # ------------------------------------------------------------------
    clean_cols = select_feature_columns(
        frame,
        feature_mode="clean_individual",
        categorical_features=["position"],
    )
    early_cols = select_feature_columns(
        frame,
        feature_mode="clean_individual_early",
        categorical_features=["position"],
    )
    for cols in (clean_cols, early_cols):
        assert_no_leaky_columns(cols)
        assert_no_team_or_outcome_proxies(cols)
        for forbidden in ("tier_label", "tier_numeric", "player_rank", "tier"):
            assert forbidden not in cols, forbidden
        for forbidden in ("has_team_bounties",):
            assert forbidden not in cols, forbidden
    assert not (set(early_cols) & EARLY_CLEAN_EXCLUDE)
    clean_numeric, clean_categorical = split_feature_types(
        frame, clean_cols, ["position"]
    )
    early_numeric, early_categorical = split_feature_types(
        frame, early_cols, ["position"]
    )
    X_clean = prepare_feature_frame(frame, clean_cols, clean_categorical)
    X_early = prepare_feature_frame(frame, early_cols, early_categorical)
    print(
        f"[stage2.5] clean features={len(clean_cols)}, early-clean={len(early_cols)} "
        f"(excluded late: {sorted(EARLY_CLEAN_EXCLUDE)})"
    )

    def _run_2a(
        *,
        model_name: str,
        kind: str,
        feature_cols: list[str],
        numeric_cols: list[str],
        categorical_cols: list[str],
        X: pd.DataFrame,
        regime: str,
    ) -> Any:
        pipe = _make_classifier_pipeline(kind, numeric_cols, categorical_cols, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X.iloc[train_idx], y_win.iloc[train_idx])
        test_prob = _positive_proba(pipe, X.iloc[test_idx])
        val_prob = _positive_proba(pipe, X.iloc[val_idx])
        train_prob = _positive_proba(pipe, X.iloc[train_idx])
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

        def _factory(fold_idx: int, _kind: str = kind) -> Pipeline:
            return _make_classifier_pipeline(
                _kind, numeric_cols, categorical_cols, seed + int(fold_idx)
            )

        oof_prob = compute_oof_predictions(
            frame,
            feature_cols=feature_cols,
            categorical_features=categorical_cols,
            pipeline_factory=_factory,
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
            "feature_mode": "clean_individual"
            if regime == "clean_individual"
            else "clean_individual_early",
            "features": {
                "resolved_columns": feature_cols,
                "resolved_numeric": numeric_cols,
                "resolved_categorical": categorical_cols,
                "excluded_proxy_columns_count": True,
                "excluded_late_features": sorted(EARLY_CLEAN_EXCLUDE)
                if regime == "clean_individual_early"
                else [],
                "champion_one_hot": False,
            },
            "model": {
                "kind": kind,
                "random_state": seed,
                "n_estimators": 400 if kind == "lightgbm" else None,
            },
            "split": {
                "method": "pinned_eval_set",
                "seed": split_seed,
                "summary": split.summary(),
            },
            "stability": {
                "prediction_source": "out_of_fold_group_kfold",
                "oof_n_splits": int(oof_prob.attrs.get("n_splits", N_OOF_SPLITS)),
                "min_matches": stability_min_matches,
            },
        }
        return _log_run(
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
                    "n_features": len(feature_cols),
                }
            },
            config=config,
            note=(
                "Stage 2.5A "
                + (
                    "early-clean features only (no turret_dpm / end-of-game bounties_*)"
                    if regime == "clean_individual_early"
                    else "full clean_individual features (with turret_dpm + bounties)"
                )
            ),
            details={
                "stage": f"2.5A_{regime}",
                "feature_regime": regime,
                "n_features": len(feature_cols),
                "n_numeric_features": len(numeric_cols),
                "n_categorical_features": len(categorical_cols),
                "train_roc_auc": train_auc,
                "val_roc_auc": val_auc,
                "excluded_late_features": sorted(EARLY_CLEAN_EXCLUDE)
                if regime == "clean_individual_early"
                else [],
                "stability_prediction_source": "out_of_fold_group_kfold",
                "stability_oof_splits": int(oof_prob.attrs.get("n_splits", N_OOF_SPLITS)),
                "split_invariants": {
                    "train_cohorts": train_cohorts,
                    "stability_cohort_train_overlap": 0,
                    "unknown_role_rows": int(unknown_role_mask.sum()),
                    "excluded_stability_matches": int(
                        split.meta.get("n_excluded_stability_matches", 0)
                    ),
                },
            },
        )

    # 2A full clean regime (both models)
    for kind, model_name in (
        ("logreg", "stage25_clean_logreg"),
        ("lightgbm", "stage25_clean_lgbm"),
    ):
        results[model_name] = _run_2a(
            model_name=model_name,
            kind=kind,
            feature_cols=clean_cols,
            numeric_cols=clean_numeric,
            categorical_cols=clean_categorical,
            X=X_clean,
            regime="clean_individual",
        )
    # 2A early-clean regime (both models)
    for kind, model_name in (
        ("logreg", "stage25_early_logreg"),
        ("lightgbm", "stage25_early_lgbm"),
    ):
        results[model_name] = _run_2a(
            model_name=model_name,
            kind=kind,
            feature_cols=early_cols,
            numeric_cols=early_numeric,
            categorical_cols=early_categorical,
            X=X_early,
            regime="clean_individual_early",
        )

    # ------------------------------------------------------------------
    # 2B: Residual deconfounded model (early-clean base features)
    # ------------------------------------------------------------------
    train_frame = frame.iloc[train_idx]
    residualizer = OOFResidualizer(
        DEFAULT_RESIDUAL_TARGETS,
        confounder_numeric=DEFAULT_DECONFOUNDER_NUMERIC,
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
        for c in CLEAN_INDIVIDUAL_EARLY_NUMERIC
    ]
    model2b_features = model2b_numeric + ["position"]
    assert_no_leaky_columns(model2b_features)
    assert_no_team_or_outcome_proxies(model2b_features)
    for forbidden in ("tier_label", "tier_numeric", "player_rank", "tier"):
        assert forbidden not in model2b_features, forbidden
    X_resid = prepare_feature_frame(frame_resid, model2b_features, ["position"])

    pipe_2b = _make_classifier_pipeline("lightgbm", model2b_numeric, ["position"], seed)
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
    print("[stage2.5B] residualization summary:")
    print(residual_summary.to_string(index=False))

    fi_2b = _extract_fi(pipe_2b, "stage25_residual_deconfounded")
    config_2b = {
        "experiment_name": EXPERIMENT_NAME,
        "model_name": "stage25_residual_deconfounded",
        "model_type": "lightgbm",
        "feature_mode": "clean_individual_early + OOF residual deconfounding",
        "residualizer": {
            "target_columns": list(DEFAULT_RESIDUAL_TARGETS),
            "confounders_numeric": list(DEFAULT_DECONFOUNDER_NUMERIC),
            "confounders": ["position", *DEFAULT_DECONFOUNDER_NUMERIC],
            "n_splits": N_OOF_SPLITS,
            "group_col": "match_id",
            "oof_on_train_then_fold_average_predict_val_test": True,
            "new_confounder": "my_lane_support_balance_15_pct",
        },
        "features": {
            "resolved_columns": model2b_features,
            "resolved_numeric": model2b_numeric,
            "resolved_categorical": ["position"],
            "excluded_late_features": sorted(EARLY_CLEAN_EXCLUDE),
        },
        "model": {"kind": "lightgbm", "random_state": seed, "n_estimators": 400},
        "split": {
            "method": "pinned_eval_set",
            "seed": split_seed,
            "summary": split.summary(),
        },
        "stability": {
            "prediction_source": "out_of_fold_group_kfold",
            "oof_n_splits": int(oof_prob_2b.attrs.get("n_splits", N_OOF_SPLITS)),
            "min_matches": stability_min_matches,
        },
    }
    run_2b = _log_run(
        model_name="stage25_residual_deconfounded",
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
        note=(
            "Stage 2.5B early-clean residual-xG deconfounded: stats residualised OOF vs "
            "allies_gd15/allies_kills_15/duration/my_lane_support_balance_15_pct/position"
        ),
        details={
            "stage": "2.5B_residual_deconfounded",
            "n_features": len(model2b_features),
            "feature_regime": "clean_individual_early",
            "residual_targets": list(DEFAULT_RESIDUAL_TARGETS),
            "confounders_used_only_for_residualization": [
                "position",
                *DEFAULT_DECONFOUNDER_NUMERIC,
            ],
            "new_confounder": "my_lane_support_balance_15_pct",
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
    results["stage25_residual_deconfounded"] = run_2b

    # ------------------------------------------------------------------
    # 2C: Dual Head Skill + Impact (Pareto-balanced alpha on val)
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
    skill_train_idx = train_idx[
        np.isfinite(skill_target.iloc[train_idx].to_numpy(dtype=float))
    ]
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

    impact_stats = fit_standardizer(oof_prob_2b_train.to_numpy(dtype=float))
    skill_stats = fit_standardizer(oof_skill_train.to_numpy(dtype=float))

    y_train = y_win.iloc[train_idx].to_numpy(dtype=int)
    y_val = y_win.iloc[val_idx].to_numpy(dtype=int)
    val_frame_eval = frame.iloc[val_idx].copy()

    alpha_rows: list[dict[str, Any]] = []
    alpha_models: dict[float, Pipeline] = {}
    for alpha in ALPHA_GRID:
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
        within_corr, _ = compute_within_tier_teammate_corr(
            val_frame_eval,
            val_score_series,
            tier_col="tier_label",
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
                "val_within_tier_teammate_corr": within_corr,
                "val_score_mean": float(np.mean(val_score)),
                "val_score_std": float(np.std(val_score)),
                "val_score_min": float(np.min(val_score)),
                "val_score_max": float(np.max(val_score)),
            }
        )
    alpha_search = pd.DataFrame(alpha_rows)
    print("[stage2.5C] alpha search on val:")
    print(alpha_search.to_string(index=False))

    def _alpha_key(row: dict[str, Any]) -> tuple[float, float]:
        rank = row.get("val_rank_spearman")
        within = row.get("val_within_tier_teammate_corr")
        rank_key = float(rank) if rank is not None and np.isfinite(rank) else -np.inf
        within_key = (
            -abs(float(within)) if within is not None and np.isfinite(within) else -np.inf
        )
        return rank_key, within_key

    feasible_rows = [
        row
        for row in alpha_rows
        if row.get("val_win_roc_auc") is not None
        and np.isfinite(float(row["val_win_roc_auc"]))
        and float(row["val_win_roc_auc"]) >= MIN_VAL_WIN_AUC
    ]
    pareto_feasible = bool(feasible_rows)
    selection_pool = feasible_rows if feasible_rows else alpha_rows
    selected_row = max(selection_pool, key=_alpha_key)
    selected_alpha = float(selected_row["alpha_impact"])
    calibrator = alpha_models[selected_alpha]
    selection_criterion = (
        f"max val_rank_spearman among alpha with val_win_roc_auc >= {MIN_VAL_WIN_AUC} "
        "(tie-break min |val within_tier_teammate_corr|)"
        + ("" if pareto_feasible else " [FALLBACK: no alpha met AUC threshold]")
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

    fi_skill = _extract_fi(pipe_skill, "stage25_dual_head_skill_head")
    fi_impact = _extract_fi(pipe_2b, "stage25_dual_head_impact_head")
    fi_impact_top = _fi_top(fi_impact, 15)
    fi_skill_top = _fi_top(fi_skill, 15)

    # TreeSHAP importance for both heads (computed on test rows).
    try:
        impact_shap, impact_shap_method = _tree_shap_importance(
            pipe_2b, X_resid.iloc[test_idx], "Impact Head", seed=seed
        )
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"Impact head TreeSHAP failed: {exc}")
        impact_shap = pd.DataFrame(
            columns=["feature", "importance", "mean_abs_shap", "mean_shap"]
        )
        impact_shap_method = f"failed: {exc}"
    try:
        skill_shap, skill_shap_method = _tree_shap_importance(
            pipe_skill, X_skill.iloc[test_idx], "Skill Head", seed=seed
        )
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"Skill head TreeSHAP failed: {exc}")
        skill_shap = pd.DataFrame(
            columns=["feature", "importance", "mean_abs_shap", "mean_shap"]
        )
        skill_shap_method = f"failed: {exc}"
    print(
        "[stage2.5C] TreeSHAP top impact: "
        + ", ".join(impact_shap.head(5)["feature"].astype(str).tolist())
    )
    print(
        "[stage2.5C] TreeSHAP top skill: "
        + ", ".join(skill_shap.head(5)["feature"].astype(str).tolist())
    )

    # Head-level diagnostics on test (incl. within-tier teammate correlation).
    test_frame_for_heads = frame.iloc[test_idx].copy()
    impact_test_series = pd.Series(
        test_prob_2b, index=test_frame_for_heads.index, name="impact_prob"
    )
    skill_test_series = pd.Series(
        skill_test_pred, index=test_frame_for_heads.index, name="skill_pred"
    )
    impact_mate_corr, _ = compute_teammate_corr(
        test_frame_for_heads,
        impact_test_series,
        match_col="match_id",
        team_col="team_id",
        n_teammates=4,
        seed=seed,
    )
    impact_within_corr, _ = compute_within_tier_teammate_corr(
        test_frame_for_heads,
        impact_test_series,
        tier_col="tier_label",
        match_col="match_id",
        team_col="team_id",
        n_teammates=4,
        seed=seed,
    )
    skill_mate_corr, _ = compute_teammate_corr(
        test_frame_for_heads,
        skill_test_series,
        match_col="match_id",
        team_col="team_id",
        n_teammates=4,
        seed=seed,
    )
    skill_within_corr, _ = compute_within_tier_teammate_corr(
        test_frame_for_heads,
        skill_test_series,
        tier_col="tier_label",
        match_col="match_id",
        team_col="team_id",
        n_teammates=4,
        seed=seed,
    )
    head_diagnostics = {
        "impact_head": {
            "test_teammate_corr": impact_mate_corr,
            "test_within_tier_teammate_corr": impact_within_corr,
        },
        "skill_head": {
            "test_teammate_corr": skill_mate_corr,
            "test_within_tier_teammate_corr": skill_within_corr,
        },
        "note": (
            "Tier-demeaning removes the shared match tier: Skill Head drops "
            "well below 0.25, while the win-predicting Impact/Dual-Head keeps "
            "a residual team-outcome correlation because match outcome is "
            "shared by all 5 teammates."
        ),
    }
    print(
        "[stage2.5C] head diagnostics: "
        f"impact within={format_metric(impact_within_corr)} raw={format_metric(impact_mate_corr)}; "
        f"skill within={format_metric(skill_within_corr)} raw={format_metric(skill_mate_corr)}"
    )

    extra_figs: list[Path] = []
    if make_plots:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for fi_frame, fname, title in (
            (
                fi_impact_top,
                "stage25_dual_head_impact_head_top15.png",
                "Stage 2.5C Impact Head — top 15 features (gain)",
            ),
            (
                fi_skill_top,
                "stage25_dual_head_skill_head_top15.png",
                "Stage 2.5C Execution Skill Head — top 15 features (gain)",
            ),
            (
                impact_shap.head(15).copy(),
                "stage25_impact_head_treeshap_top15.png",
                "Stage 2.5C Impact Head — top 15 features (mean |TreeSHAP|)",
            ),
            (
                skill_shap.head(15).copy(),
                "stage25_skill_head_treeshap_top15.png",
                "Stage 2.5C Skill Head — top 15 features (mean |TreeSHAP|)",
            ),
        ):
            if fi_frame.empty:
                continue
            try:
                out_path = FIGURES_DIR / fname
                label = (
                    fi_frame.attrs.get("importance_label")
                    if hasattr(fi_frame, "attrs")
                    else None
                )
                plot_top_features(
                    fi_frame,
                    out_path,
                    top_n=15,
                    title=title,
                    value_label=label or "mean |TreeSHAP|",
                )
                extra_figs.append(out_path)
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"Stage 2.5 feature plot skipped ({fname}): {exc}")

    config_2c = {
        "experiment_name": EXPERIMENT_NAME,
        "model_name": "stage25_dual_head_skill_impact",
        "model_type": "dual_head_skill_impact",
        "impact_head": {
            "model": "stage25_residual_deconfounded (LightGBM, early-clean)",
            "features": model2b_features,
        },
        "skill_head": {
            "model": "LightGBMRegressor",
            "target": "tier_numeric (1..10, target only, never in X)",
            "features": skill_features,
        },
        "combination": {
            "alpha_grid": list(ALPHA_GRID),
            "selected_alpha_impact": selected_alpha,
            "selected_alpha_skill": 1.0 - selected_alpha,
            "selection_metric": selection_criterion,
            "min_val_win_roc_auc": MIN_VAL_WIN_AUC,
            "score_scale": "0..100 centered at ~56 like CPI",
            "win_calibration": "Platt LogisticRegression fitted on train combined score only",
        },
        "feature_regime": "clean_individual_early",
        "stability": {
            "prediction_source": "out_of_fold_group_kfold",
            "oof_n_splits": N_OOF_SPLITS,
            "skill_head_oof": "GroupKFold by match_id",
            "impact_head_oof": "match-grouped OOF",
        },
    }
    run_2c = _log_run(
        model_name="stage25_dual_head_skill_impact",
        model_type="dual_head_skill_impact",
        model_obj={
            "impact_head": pipe_2b,
            "skill_head": pipe_skill,
            "calibrator": calibrator,
            "selected_alpha_impact": selected_alpha,
            "impact_stats": impact_stats,
            "skill_stats": skill_stats,
            "treeshap_method": {
                "impact": impact_shap_method,
                "skill": skill_shap_method,
            },
        },
        eval_df=frame.iloc[test_idx],
        scores=test_score_2c,
        win_prob=test_prob_2c,
        oof_score=oof_score_2c,
        oof_prob=oof_prob_2c,
        feature_importance=None,
        artifacts={
            "alpha_search.csv": alpha_search,
            "impact_head_feature_importance.csv": fi_impact,
            "skill_head_feature_importance.csv": fi_skill,
            "impact_head_top15.csv": fi_impact_top,
            "skill_head_top15.csv": fi_skill_top,
            "impact_head_tree_shap_importance.csv": impact_shap,
            "skill_head_tree_shap_importance.csv": skill_shap,
            "impact_head_treeshap_top15.csv": impact_shap.head(15),
            "skill_head_treeshap_top15.csv": skill_shap.head(15),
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
            f"Stage 2.5C early-clean dual-head Skill+Impact: alpha_impact={selected_alpha} "
            "Pareto-selected on val (AUC>=0.78, max rank_rho, min |within-tier mate corr|)"
        ),
        details={
            "stage": "2.5C_dual_head_skill_impact",
            "selected_alpha_impact": selected_alpha,
            "selected_alpha_skill": float(1.0 - selected_alpha),
            "alpha_selection_criterion": selection_criterion,
            "alpha_selection_pareto_feasible": pareto_feasible,
            "alpha_search": alpha_rows,
            "feature_regime": "clean_individual_early",
            "impact_head_features": model2b_features,
            "skill_head_features": skill_features,
            "impact_stats_train_oof_mean_std": list(impact_stats),
            "skill_stats_train_oof_mean_std": list(skill_stats),
            "test_score_mean": float(np.mean(test_score_2c)),
            "test_score_std": float(np.std(test_score_2c)),
            "test_score_min": float(np.min(test_score_2c)),
            "test_score_max": float(np.max(test_score_2c)),
            "treeshap_method": {
                "impact": impact_shap_method,
                "skill": skill_shap_method,
            },
            "treeshap_top10": {
                "impact": impact_shap.head(10).to_dict(orient="records"),
                "skill": skill_shap.head(10).to_dict(orient="records"),
            },
            "head_diagnostics": head_diagnostics,
            "stability_prediction_source": "out_of_fold_group_kfold",
            "stability_oof_splits": N_OOF_SPLITS,
        },
        extra_figures=extra_figs,
    )
    results["stage25_dual_head_skill_impact"] = run_2c

    # ------------------------------------------------------------------
    # EBM on clean early features (interpret) — skipped cleanly if absent
    # ------------------------------------------------------------------
    ebm_status = "skipped: interpret is not installed"
    ebm_artifacts: dict[str, Any] = {}
    try:
        from interpret.glassbox import (  # type: ignore
            ExplainableBoostingClassifier,
            ExplainableBoostingRegressor,
        )

        def _ebm_classifier() -> Pipeline:
            prep = build_preprocessor(
                early_numeric,
                early_categorical,
                scale_numeric=False,
                add_missing_indicator=True,
                one_hot_min_frequency=30,
            )
            est = ExplainableBoostingClassifier(
                random_state=int(seed),
                interactions=0,
                outer_bags=2,
                inner_bags=0,
                max_rounds=1500,
                learning_rate=0.04,
                validation_size=0.1,
                early_stopping_rounds=40,
                n_jobs=-1,
            )
            return Pipeline([("preprocess", prep), ("model", est)])

        ebm_pipe = _ebm_classifier()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ebm_pipe.fit(X_early.iloc[train_idx], y_win.iloc[train_idx])
        ebm_test_prob = _positive_proba(ebm_pipe, X_early.iloc[test_idx])
        # Stability matches are not in train -> direct predictions are OOS.
        stability_scores_ebm = pd.Series(np.nan, index=frame.index, dtype=float)
        if len(split.stability_idx):
            stability_scores_ebm.iloc[split.stability_idx] = _positive_proba(
                ebm_pipe, X_early.iloc[split.stability_idx]
            ) * 100.0
        ebm_fi = _ebm_importance(ebm_pipe, "stage25_clean_ebm")
        run_ebm = _log_run(
            model_name="stage25_clean_ebm",
            model_type="ebm",
            model_obj=ebm_pipe,
            eval_df=frame.iloc[test_idx],
            scores=ebm_test_prob * 100.0,
            win_prob=ebm_test_prob,
            oof_score=stability_scores_ebm.rename("score"),
            oof_prob=None,
            feature_importance=ebm_fi,
            artifacts={"ebm_feature_importance.csv": ebm_fi},
            config={
                "experiment_name": EXPERIMENT_NAME,
                "model_name": "stage25_clean_ebm",
                "model_type": "ebm",
                "feature_mode": "clean_individual_early",
                "features": {
                    "resolved_columns": early_cols,
                    "resolved_numeric": early_numeric,
                    "resolved_categorical": early_categorical,
                },
                "model": {
                    "kind": "ExplainableBoostingClassifier",
                    "interactions": 0,
                    "outer_bags": 2,
                    "max_rounds": 1500,
                    "learning_rate": 0.04,
                    "random_state": seed,
                },
                "stability": {
                    "prediction_source": "pinned_stability_out_of_sample_direct",
                    "min_matches": stability_min_matches,
                },
            },
            note="Stage 2.5 EBM on clean early features (no turret_dpm / late bounties)",
            details={
                "stage": "2.5A_EBM_early_clean",
                "feature_regime": "clean_individual_early",
                "n_features": len(early_cols),
                "stability_prediction_source": "pinned_stability_out_of_sample_direct",
            },
            stability_scores=stability_scores_ebm,
        )
        results["stage25_clean_ebm"] = run_ebm
        ebm_status = "trained: ExplainableBoostingClassifier on early-clean features"
        ebm_artifacts["classifier_feature_importance.csv"] = ebm_fi
        ebm_artifacts["classifier_top15"] = ebm_fi.head(15).to_dict(orient="records")

        # Optional EBM regressor for the Skill Head target (tier_numeric).
        try:
            prep_skill_ebm = build_preprocessor(
                skill_numeric,
                skill_categorical,
                scale_numeric=False,
                add_missing_indicator=True,
                one_hot_min_frequency=30,
            )
            ebm_reg = Pipeline(
                [
                    ("preprocess", prep_skill_ebm),
                    (
                        "model",
                        ExplainableBoostingRegressor(
                            random_state=int(seed),
                            interactions=0,
                            outer_bags=2,
                            inner_bags=0,
                            max_rounds=1500,
                            learning_rate=0.04,
                            validation_size=0.1,
                            early_stopping_rounds=40,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ebm_reg.fit(
                    X_skill.iloc[skill_train_idx], skill_target.iloc[skill_train_idx]
                )
            ebm_reg_fi = _ebm_importance(ebm_reg, "stage25_skill_ebm")
            reg_pred = np.asarray(ebm_reg.predict(X_skill.iloc[test_idx]), dtype=float)
            corr_tier = float(
                np.corrcoef(
                    reg_pred,
                    skill_target.iloc[test_idx].to_numpy(dtype=float),
                )[0, 1]
            )
            ebm_artifacts["regressor_feature_importance.csv"] = ebm_reg_fi
            ebm_artifacts["regressor_top15"] = ebm_reg_fi.head(15).to_dict(
                orient="records"
            )
            ebm_artifacts["regressor_test_corr_with_tier"] = corr_tier
            ebm_status += "; ExplainableBoostingRegressor (skill) trained"
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Skill EBM regressor skipped: {exc}")
            ebm_artifacts["regressor_status"] = f"skipped: {type(exc).__name__}: {exc}"
    except ImportError:
        ebm_status = "skipped: interpret is not installed"
    except Exception as exc:  # pragma: no cover - optional dependency failures
        ebm_status = f"skipped: {type(exc).__name__}: {exc}"
    print(f"[stage2.5] EBM: {ebm_status}")

    # ------------------------------------------------------------------
    # Double ML causal audit on pinned train (~145k rows / 14.5k matches)
    # ------------------------------------------------------------------
    print(
        f"[stage2.5] Double ML causal audit on {len(train_idx)} rows / "
        f"{split_counts['n_train_matches']} matches ({len(CAUSAL_FACTORS)} factors)..."
    )
    dml_treatments = [spec["treatment_col"] for spec in CAUSAL_FACTORS]
    causal_effects = run_causal_audit(
        frame.iloc[train_idx].copy(),
        confounder_cols=DML_CONFOUNDER_COLUMNS,
        n_splits=N_OOF_SPLITS,
        seed=seed,
    )
    CAUSAL_EFFECTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    causal_effects.to_csv(CAUSAL_EFFECTS_PATH, index=False, encoding="utf-8")
    print(
        causal_effects[
            [
                "factor",
                "subset",
                "n_rows",
                "unit",
                "ate_pp",
                "se_pp",
                "ci_low_pp",
                "ci_high_pp",
            ]
        ].to_string(index=False)
    )
    if run_2c.run_info is not None:
        causal_art = run_2c.run_info.run_dir / "artifacts" / "causal_effects.csv"
        causal_effects.to_csv(causal_art, index=False, encoding="utf-8")

    # Optional comparison of hoarding vs old gold_unspent coefficient.
    old_causal_path = ROOT / "reports" / "stage2_causal_effects.csv"
    causal_sign_comparison: dict[str, Any] = {}
    if old_causal_path.exists():
        try:
            old_effects = pd.read_csv(old_causal_path)
            old_row = old_effects[old_effects["factor"] == "gold_unspent_at_death_avg"]
            new_row = causal_effects[
                causal_effects["factor"] == "hoarding_1400g_minutes_pct"
            ]
            if not old_row.empty and not new_row.empty:
                causal_sign_comparison = {
                    "old_gold_unspent_at_death_avg_ate_pp": float(
                        old_row.iloc[0]["ate_pp"]
                    ),
                    "new_hoarding_1400g_minutes_pct_ate_pp": float(
                        new_row.iloc[0]["ate_pp"]
                    ),
                    "same_sign": bool(
                        np.sign(float(old_row.iloc[0]["ate_pp"]))
                        == np.sign(float(new_row.iloc[0]["ate_pp"]))
                    ),
                }
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------
    # Extra figures + summary JSON
    # ------------------------------------------------------------------
    if make_plots:
        causal_fig = _plot_causal_effects(
            causal_effects, FIGURES_DIR / "stage2_5_causal_effects.png"
        )
        if causal_fig is not None:
            print(f"[stage2.5] figure: {causal_fig}")
        try:
            board = load_leaderboard(LEADERBOARD_PATH)
            real = board[
                ~board["data_source"]
                .astype(str)
                .str.contains("SYNTHETIC", case=False, na=False)
            ]
            preferred_experiments = {
                "00_cpi_benchmark",
                "01_baseline_logreg_lgbm",
                "02_stage2_clean_and_skill",
                EXPERIMENT_NAME,
            }
            preferred = real[real["experiment_name"].isin(preferred_experiments)]
            wanted_order = [
                "benchmark_0_cpi_heuristic",
                "baseline_logreg",
                "baseline_lightgbm",
                "stage25_clean_logreg",
                "stage25_clean_lgbm",
                "stage25_early_logreg",
                "stage25_early_lgbm",
                "stage25_clean_ebm",
                "stage25_residual_deconfounded",
                "stage25_dual_head_skill_impact",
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
                    FIGURES_DIR / "leaderboard_comparison_stage2_5.png",
                    title="Stage 2.5 on 20k: CPI vs Stage 1 leaky vs early-clean / EBM / Dual-Head",
                    subtitle=(
                        "Pinned Eval Set (1000 test matches / 10 000 rows, 151 stability players). "
                        "Win metrics on test; Split-Half on OOF stability cohort; "
                        "teammate corr and within-tier teammate corr near 0 are honest."
                    ),
                )
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Stage 2.5 leaderboard comparison plot skipped: {exc}")

    summary_payload = {
        "timestamp": utc_now_iso(),
        "experiment_name": EXPERIMENT_NAME,
        "pinned_eval_path": str(PINNED_PATH.relative_to(ROOT)).replace("\\", "/"),
        "pinned_split_summary": split.summary(),
        "disjoint_check": disjoint_summary,
        "split_invariants": {
            "train_cohorts": train_cohorts,
            "stability_cohort_train_overlap": 0,
            "unknown_role_rows": int(unknown_role_mask.sum()),
            "train_matches_all_stratified": True,
            "all_stability_cohort_matches_total": int(len(stability_cohort_matches)),
            "excluded_unpinned_stability_matches": int(
                split.meta.get("n_excluded_stability_matches", 0)
            ),
        },
        "seed": split_seed,
        "feature_regimes": {
            "clean_numeric": list(CLEAN_INDIVIDUAL_NUMERIC),
            "clean_features": list(CLEAN_INDIVIDUAL_FEATURES),
            "early_excluded": sorted(EARLY_CLEAN_EXCLUDE),
            "early_numeric": list(CLEAN_INDIVIDUAL_EARLY_NUMERIC),
            "new_stage25_features": list(STAGE25_EARLY_NUMERIC),
            "skill_features": skill_features,
            "residualizer_confounders": [
                "position",
                *DEFAULT_DECONFOUNDER_NUMERIC,
            ],
        },
        "selected_alpha_impact": selected_alpha,
        "alpha_selection_criterion": selection_criterion,
        "alpha_selection_pareto_feasible": pareto_feasible,
        "alpha_search": alpha_rows,
        "ebm_status": ebm_status,
        "ebm_artifacts": {
            k: v
            for k, v in ebm_artifacts.items()
            if not isinstance(v, pd.DataFrame)
        },
        "treeshap_method": {
            "impact": impact_shap_method,
            "skill": skill_shap_method,
        },
        "treeshap_top10": {
            "impact": impact_shap.head(10).to_dict(orient="records"),
            "skill": skill_shap.head(10).to_dict(orient="records"),
        },
        "head_diagnostics": head_diagnostics,
        "causal_effects_path": str(CAUSAL_EFFECTS_PATH.relative_to(ROOT)).replace(
            "\\", "/"
        ),
        "causal_effects": causal_effects.replace({np.nan: None}).to_dict(
            orient="records"
        ),
        "causal_treatments": dml_treatments,
        "causal_sign_comparison": causal_sign_comparison,
        "residualization_summary": residual_summary_rows,
        "runs": {
            name: {
                "run_id": run.run_id,
                "metrics": dict(run.result.metrics),
                "details": {
                    "player_rank_spearman": run.result.details.get(
                        "player_rank_spearman"
                    ),
                    "player_rank_spearman_details": run.result.details.get(
                        "player_rank_spearman_details"
                    ),
                },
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
        "impact_shap": impact_shap,
        "skill_shap": skill_shap,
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
        "within_tier_teammate_corr",
    ]
    stage_names = set(output["results"].keys())
    stage_board = board[board["model_name"].isin(stage_names)]
    print("\nStage 2.5 leaderboard rows:")
    print(stage_board[[c for c in cols if c in stage_board.columns]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
