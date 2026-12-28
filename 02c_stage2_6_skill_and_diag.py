#!/usr/bin/env python
"""Stage 2.6: Skill Head pre-15m timeline features + role Z-scores + diagnostics.

Runs on the frozen Pinned Eval Set (``configs/pinned_eval_ids.json``) without
changing any pinned match id.  By default every match where ANY player had
``had_afk_teammate == True`` is removed from **train only**; val/test/stability
stay the frozen sets (and evaluator details include the clean ``test_no_afk``
slice).

What is compared in one run:

* ``stage26_skill_baseline`` -- Stage 2.5 Skill Head (``SKILL_HEAD_FEATURES``)
  fitted on the AFK-clean train.
* ``stage26_skill_enhanced`` -- same target (``tier_numeric``) + strictly
  minutes 1..15 timeline features (CS/XP pace, opponent diffs, early gold
  hoarding, roam entropy/changes) + role Z-scores fitted on train only.
* ``stage26_dual_head_baseline`` / ``stage26_dual_head_enhanced`` -- the same
  Impact Head (early-clean residual-xG LightGBM, AFK-clean train) combined
  with baseline / enhanced Skill Head via the Pareto alpha selection on val.

Also writes ``reports/stage2_6_summary.json`` with the before/after table,
head-level player-rank diagnostics by role, stability-cohort tier/position
distribution and AFK-filter accounting.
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

from sklearn.pipeline import Pipeline

from src.common import format_metric, utc_now_iso, write_json
from src.config import set_seed
from src.data import data_source_label, load_player_match
from src.deconfound import (
    DEFAULT_DECONFOUNDER_NUMERIC,
    DEFAULT_RESIDUAL_TARGETS,
    OOFResidualizer,
    build_stage2_feature_frame,
    oof_group_regression,
)
from src.evaluator import (
    ValidationHarness,
    compute_player_rank_spearman,
    compute_rank_metrics,
    compute_teammate_corr,
    compute_win_metrics,
    compute_within_tier_teammate_corr,
    load_leaderboard,
)
from src.features import (
    CLEAN_INDIVIDUAL_EARLY_NUMERIC,
    EARLY_CLEAN_EXCLUDE,
    SKILL_HEAD_CATEGORICAL,
    SKILL_HEAD_FEATURES,
    SKILL_HEAD_NUMERIC,
    STAGE26_ROLE_Z_BASE,
    STAGE26_SKILL_HEAD_FEATURES,
    STAGE26_SKILL_HEAD_NUMERIC,
    STAGE26_TIMELINE_NUMERIC,
    _clean_feature_name,
    assert_no_leaky_columns,
    assert_no_team_or_outcome_proxies,
    build_preprocessor,
    extract_feature_importance,
    prepare_feature_frame,
    resolve_player_rank,
)
from src.plotting import plot_leaderboard_comparison, plot_top_features
from src.role_features import ROLE_Z_FEATURES, add_role_z_features
from src.splits import (
    DEFAULT_STABILITY_MIN_MATCHES,
    assert_pinned_disjoint,
    load_pinned_eval_ids,
    make_pinned_splits,
    make_pinned_stability_eval,
)
from src.stability import positive_class_proba
from src.stage2 import (
    combine_dual_head,
    fit_standardizer,
    fit_win_calibrator,
    predict_win_prob,
)
from src.timeline_features import (
    TIMELINE_EARLY_FEATURES,
    add_timeline_early_features,
)
from src.tracker import ExperimentTracker

EXPERIMENT_NAME = "02c_stage2_6_skill_and_diag"
PINNED_PATH = ROOT / "configs" / "pinned_eval_ids.json"
LEADERBOARD_PATH = ROOT / "reports" / "leaderboard.csv"
SUMMARY_PATH = ROOT / "reports" / "stage2_6_summary.json"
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


def _make_skill_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    seed: int,
) -> Pipeline:
    prep = build_preprocessor(
        list(numeric_features),
        list(categorical_features),
        scale_numeric=False,
        add_missing_indicator=True,
        one_hot_min_frequency=30,
    )
    est = _make_lgbm_regressor(seed)
    return Pipeline([("preprocess", prep), ("model", est)])


def _make_classifier_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    seed: int,
) -> Pipeline:
    prep = build_preprocessor(
        list(numeric_features),
        list(categorical_features),
        scale_numeric=False,
        add_missing_indicator=True,
        one_hot_min_frequency=30,
    )
    est = _make_lgbm_classifier(seed)
    return Pipeline([("preprocess", prep), ("model", est)])


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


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


def _scores_metrics_line(model_name: str, metrics: dict[str, Any]) -> str:
    return (
        f"[{model_name}] "
        f"win_auc={format_metric(metrics.get('win_roc_auc'))} "
        f"rank_rho={format_metric(metrics.get('rank_spearman'))} "
        f"adj_auc={format_metric(metrics.get('adjacent_tier_auc'))} "
        f"sh_r={format_metric(metrics.get('split_half_r'))} "
        f"mate_corr={format_metric(metrics.get('teammate_corr'))} "
        f"within_tier={format_metric(metrics.get('within_tier_teammate_corr'))}"
    )


def _positive_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return positive_class_proba(pipe, X)


def _afk_match_ids(frame: pd.DataFrame) -> set[str]:
    if "match_id" not in frame.columns or "had_afk_teammate" not in frame.columns:
        return set()
    series = frame["had_afk_teammate"]
    if pd.api.types.is_bool_dtype(series):
        flags = series.fillna(False).astype(bool)
    else:
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().any():
            flags = numeric.fillna(0).ne(0)
        else:
            text = series.astype("string").str.strip().str.lower()
            flags = text.isin(["true", "1", "yes", "y", "t"]).fillna(False)
    return set(
        frame.loc[flags.to_numpy(), "match_id"].astype(str).unique().tolist()
    )


def _stability_score_series(
    frame: pd.DataFrame, idx: np.ndarray, values: np.ndarray
) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype="float64", name="score")
    out.iloc[idx] = np.asarray(values, dtype=float)
    return out


def _metric_row(
    name: str, run: Any, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    row = {
        "model_name": name,
        "run_id": run.run_id,
        "win_roc_auc": run.result.metrics.get("win_roc_auc"),
        "win_logloss": run.result.metrics.get("win_logloss"),
        "rank_spearman": run.result.metrics.get("rank_spearman"),
        "adjacent_tier_auc": run.result.metrics.get("adjacent_tier_auc"),
        "split_half_r": run.result.metrics.get("split_half_r"),
        "split_half_spearman": run.result.metrics.get("split_half_spearman"),
        "within_player_win_auc": run.result.metrics.get(
            "within_player_win_auc"
        ),
        "within_player_on_role_win_auc": run.result.metrics.get(
            "within_player_on_role_win_auc"
        ),
        "within_player_score_std": run.result.metrics.get(
            "within_player_score_std"
        ),
        "on_role_split_half_r": run.result.metrics.get(
            "on_role_split_half_r"
        ),
        "on_role_split_half_spearman": run.result.metrics.get(
            "on_role_split_half_spearman"
        ),
        "autofill_rate_pct": run.result.metrics.get("autofill_rate_pct"),
        "autofill_score_delta": run.result.metrics.get(
            "autofill_score_delta"
        ),
        "teammate_corr": run.result.metrics.get("teammate_corr"),
        "within_tier_teammate_corr": run.result.metrics.get(
            "within_tier_teammate_corr"
        ),
        "player_rank_spearman": run.result.details.get("player_rank_spearman"),
        "player_rank_spearman_role_adjusted": run.result.details.get(
            "player_rank_spearman_role_adjusted"
        ),
        "player_rank_spearman_by_role": run.result.details.get(
            "player_rank_spearman_by_role"
        ),
    }
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def run_experiment(
    *,
    data_path: str | Path | None = None,
    timeline_path: str | Path | None = None,
    seed: int = SEED,
    make_plots: bool = True,
    exclude_afk_train: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    df = load_player_match(data_path)
    if df.attrs.get("is_demo"):
        print("[stage2.6] WARNING: running on SYNTHETIC DEMO data")

    pinned = load_pinned_eval_ids(PINNED_PATH)
    if pinned is None:
        raise FileNotFoundError(
            f"Frozen pinned eval file not found: {PINNED_PATH}. "
            "Stage 2.6 must run on the existing frozen Pinned Eval Set."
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

    frame = build_stage2_feature_frame(df)
    frame = add_timeline_early_features(frame, timeline_path=timeline_path)
    if "player_rank" not in frame.columns:
        frame["player_rank"] = resolve_player_rank(frame)
    if "tier_numeric" in frame.columns and pd.to_numeric(
        frame["tier_numeric"], errors="coerce"
    ).notna().any():
        skill_target = pd.to_numeric(frame["tier_numeric"], errors="coerce").astype(float)
    else:
        skill_target = resolve_player_rank(frame).astype(float)
    frame["_skill_target"] = skill_target

    val_idx = split.val_idx
    test_idx = split.test_idx
    stability_idx = split.stability_idx
    train_idx = split.train_idx
    y_win = pd.to_numeric(frame["win"], errors="coerce").astype(int)

    # --- AFK match filter on train only ---------------------------------
    afk_matches = _afk_match_ids(frame)
    train_matches_before = set(
        frame.iloc[train_idx]["match_id"].astype(str).unique().tolist()
    )
    removed_train_matches = sorted(train_matches_before & afk_matches)
    if exclude_afk_train and removed_train_matches:
        keep_mask = ~frame.iloc[train_idx]["match_id"].astype(str).isin(
            set(removed_train_matches)
        ).to_numpy()
        train_idx = train_idx[keep_mask]
    train_matches_after = set(
        frame.iloc[train_idx]["match_id"].astype(str).unique().tolist()
    )
    afk_info = {
        "exclude_afk_train": bool(exclude_afk_train),
        "n_afk_matches_total": int(len(afk_matches)),
        "n_train_matches_before": int(len(train_matches_before)),
        "n_train_matches_removed": int(len(removed_train_matches))
        if exclude_afk_train
        else 0,
        "n_train_matches_after": int(len(train_matches_after)),
        "n_train_rows_before": int(len(split.train_idx)),
        "n_train_rows_after": int(len(train_idx)),
        "n_afk_matches_in_test": int(
            len(
                set(frame.iloc[test_idx]["match_id"].astype(str).unique())
                & afk_matches
            )
        ),
        "n_afk_matches_in_stability": int(
            len(
                set(frame.iloc[stability_idx]["match_id"].astype(str).unique())
                & afk_matches
            )
        ),
    }
    print(
        "[stage2.6] AFK filter: "
        f"removed {afk_info['n_train_matches_removed']} train matches "
        f"({afk_info['n_train_rows_before']} -> {afk_info['n_train_rows_after']} rows)"
    )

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

    train_match_ids = frame.iloc[train_idx]["match_id"].astype(str).unique()

    # --- Role Z-score features fitted strictly on (AFK-clean) train ------
    train_mask_full = np.zeros(len(frame), dtype=bool)
    train_mask_full[train_idx] = True
    frame, role_z_info = add_role_z_features(
        frame,
        base_columns=STAGE26_ROLE_Z_BASE,
        train_mask=train_mask_full,
        position_col="position",
    )

    # --- Skill feature matrices ------------------------------------------
    baseline_skill_features = list(SKILL_HEAD_FEATURES)
    enhanced_skill_features = list(STAGE26_SKILL_HEAD_FEATURES)
    for cols in (baseline_skill_features, enhanced_skill_features):
        assert_no_leaky_columns(cols)
        assert_no_team_or_outcome_proxies(cols)
    for column in enhanced_skill_features:
        if column not in frame.columns:
            raise KeyError(f"Stage 2.6 enhanced skill feature missing: {column}")

    baseline_numeric = [c for c in baseline_skill_features if c != "position"]
    enhanced_numeric = [c for c in enhanced_skill_features if c != "position"]
    X_skill_baseline = prepare_feature_frame(
        frame, baseline_skill_features, SKILL_HEAD_CATEGORICAL
    )
    X_skill_enhanced = prepare_feature_frame(
        frame, enhanced_skill_features, SKILL_HEAD_CATEGORICAL
    )

    # --- Fit Skill Heads (final model + train OOF for standardizer) ------
    skill_variants: dict[str, dict[str, Any]] = {}
    for variant, feature_cols, numeric_cols, X in (
        ("baseline", baseline_skill_features, baseline_numeric, X_skill_baseline),
        ("enhanced", enhanced_skill_features, enhanced_numeric, X_skill_enhanced),
    ):
        print(f"[stage2.6] fitting skill head ({variant}, {len(feature_cols)} features)...")
        pipe = _make_skill_pipeline(numeric_cols, SKILL_HEAD_CATEGORICAL, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X.iloc[train_idx], skill_target.iloc[train_idx])

        def _factory(fold_idx: int, _numeric: list[str] = numeric_cols) -> Pipeline:
            return _make_skill_pipeline(
                _numeric, SKILL_HEAD_CATEGORICAL, seed + int(fold_idx)
            )

        oof_train = oof_group_regression(
            frame.iloc[train_idx],
            feature_cols=feature_cols,
            target_col="_skill_target",
            model_factory=_factory,
            categorical_features=SKILL_HEAD_CATEGORICAL,
            group_col="match_id",
            n_splits=N_OOF_SPLITS,
        )
        val_pred = np.asarray(pipe.predict(X.iloc[val_idx]), dtype=float)
        test_pred = np.asarray(pipe.predict(X.iloc[test_idx]), dtype=float)
        stability_pred = np.asarray(pipe.predict(X.iloc[stability_idx]), dtype=float)
        train_pred = np.asarray(pipe.predict(X.iloc[train_idx]), dtype=float)
        skill_variants[variant] = {
            "pipe": pipe,
            "feature_cols": feature_cols,
            "numeric_cols": numeric_cols,
            "X": X,
            "oof_train": oof_train,
            "val_pred": val_pred,
            "test_pred": test_pred,
            "stability_pred": stability_pred,
            "train_pred": train_pred,
            "fi": _extract_fi(pipe, f"stage26_skill_{variant}"),
        }
        print(
            f"[stage2.6] skill head ({variant}) test corr with tier = "
            f"{np.corrcoef(test_pred, skill_target.iloc[test_idx])[0, 1]:.4f}"
        )

    # --- Impact Head (early-clean residual xG, AFK-clean train) -----------
    print("[stage2.6] fitting residualizer + impact head (AFK-clean train)...")
    residualizer = OOFResidualizer(
        DEFAULT_RESIDUAL_TARGETS,
        confounder_numeric=DEFAULT_DECONFOUNDER_NUMERIC,
        n_splits=N_OOF_SPLITS,
        seed=seed,
    )
    train_residuals = residualizer.fit_transform(
        frame.iloc[train_idx], group_col="match_id"
    )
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
    X_resid = prepare_feature_frame(frame_resid, model2b_features, ["position"])

    pipe_impact = _make_classifier_pipeline(
        model2b_numeric, ["position"], seed
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe_impact.fit(X_resid.iloc[train_idx], y_win.iloc[train_idx])

    def _impact_factory(fold_idx: int) -> Pipeline:
        return _make_classifier_pipeline(
            model2b_numeric, ["position"], seed + int(fold_idx)
        )

    from src.stability import compute_oof_predictions

    oof_impact_train = compute_oof_predictions(
        frame_resid.iloc[train_idx],
        feature_cols=model2b_features,
        categorical_features=["position"],
        pipeline_factory=_impact_factory,
        target_col="win",
        group_col="match_id",
        n_splits=N_OOF_SPLITS,
        seed=seed,
        stratify=True,
        rank_col="player_rank",
    )
    impact_val_pred = _positive_proba(pipe_impact, X_resid.iloc[val_idx])
    impact_test_pred = _positive_proba(pipe_impact, X_resid.iloc[test_idx])
    impact_stability_pred = _positive_proba(
        pipe_impact, X_resid.iloc[stability_idx]
    )
    fi_impact = _extract_fi(pipe_impact, "stage26_impact_head")

    y_train = y_win.iloc[train_idx].to_numpy(dtype=int)
    y_val = y_win.iloc[val_idx].to_numpy(dtype=int)
    val_frame_eval = frame.iloc[val_idx].copy()

    # --- Build dual heads (alpha selection on val) -------------------------
    dual_variants: dict[str, dict[str, Any]] = {}
    for variant, skill in skill_variants.items():
        print(f"[stage2.6] building dual head ({variant})...")
        impact_stats = fit_standardizer(oof_impact_train.to_numpy(dtype=float))
        skill_stats = fit_standardizer(
            skill["oof_train"].to_numpy(dtype=float)
        )
        alpha_rows: list[dict[str, Any]] = []
        calibrators: dict[float, Any] = {}
        for alpha in ALPHA_GRID:
            train_score = combine_dual_head(
                oof_impact_train.to_numpy(dtype=float),
                skill["oof_train"].to_numpy(dtype=float),
                alpha=float(alpha),
                impact_stats=impact_stats,
                skill_stats=skill_stats,
            )
            val_score = combine_dual_head(
                impact_val_pred,
                skill["val_pred"],
                alpha=float(alpha),
                impact_stats=impact_stats,
                skill_stats=skill_stats,
            )
            calibrator = fit_win_calibrator(train_score, y_train)
            calibrators[float(alpha)] = calibrator
            val_prob = predict_win_prob(calibrator, val_score)
            val_score_series = pd.Series(
                val_score, index=val_frame_eval.index, name="score"
            )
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
                    "val_rank_spearman": rank_metrics.get("rank_spearman"),
                    "val_adjacent_tier_auc": rank_metrics.get("adjacent_tier_auc"),
                    "val_teammate_corr": mate_corr,
                    "val_within_tier_teammate_corr": within_corr,
                }
            )

        def _alpha_key(row: dict[str, Any]) -> tuple[float, float]:
            rank = row.get("val_rank_spearman")
            within = row.get("val_within_tier_teammate_corr")
            rank_key = (
                float(rank) if rank is not None and np.isfinite(rank) else -np.inf
            )
            within_key = (
                -abs(float(within))
                if within is not None and np.isfinite(within)
                else -np.inf
            )
            return rank_key, within_key

        feasible = [
            row
            for row in alpha_rows
            if row.get("val_win_roc_auc") is not None
            and np.isfinite(float(row["val_win_roc_auc"]))
            and float(row["val_win_roc_auc"]) >= MIN_VAL_WIN_AUC
        ]
        pareto_feasible = bool(feasible)
        selected_row = max(feasible if feasible else alpha_rows, key=_alpha_key)
        selected_alpha = float(selected_row["alpha_impact"])
        calibrator = calibrators[selected_alpha]
        selection_criterion = (
            f"max val_rank_spearman among alpha with val_win_roc_auc >= {MIN_VAL_WIN_AUC} "
            "(tie-break min |val within_tier_teammate_corr|)"
            + ("" if pareto_feasible else " [FALLBACK: no alpha met AUC threshold]")
        )
        test_score = combine_dual_head(
            impact_test_pred,
            skill["test_pred"],
            alpha=selected_alpha,
            impact_stats=impact_stats,
            skill_stats=skill_stats,
        )
        test_prob = predict_win_prob(calibrator, test_score)
        stability_score = combine_dual_head(
            impact_stability_pred,
            skill["stability_pred"],
            alpha=selected_alpha,
            impact_stats=impact_stats,
            skill_stats=skill_stats,
        )
        train_oof_score = combine_dual_head(
            oof_impact_train.to_numpy(dtype=float),
            skill["oof_train"].to_numpy(dtype=float),
            alpha=selected_alpha,
            impact_stats=impact_stats,
            skill_stats=skill_stats,
        )
        dual_variants[variant] = {
            "selected_alpha": selected_alpha,
            "alpha_rows": alpha_rows,
            "selection_criterion": selection_criterion,
            "pareto_feasible": pareto_feasible,
            "impact_stats": impact_stats,
            "skill_stats": skill_stats,
            "calibrator": calibrator,
            "test_score": test_score,
            "test_prob": test_prob,
            "val_score": combine_dual_head(
                impact_val_pred,
                skill["val_pred"],
                alpha=selected_alpha,
                impact_stats=impact_stats,
                skill_stats=skill_stats,
            ),
            "stability_score": stability_score,
            "train_oof_score": train_oof_score,
        }
        print(
            f"[stage2.6] dual head ({variant}) selected alpha_impact="
            f"{selected_alpha} val_auc={format_metric(selected_row['val_win_roc_auc'])} "
            f"val_rank_rho={format_metric(selected_row['val_rank_spearman'])}"
        )

    # --- Pre-compute head player-rank diagnostics on stability ------------
    head_rank_diag: dict[str, dict[str, Any]] = {}
    for variant, skill in skill_variants.items():
        skill_stab_source = _stability_score_series(
            frame, stability_idx, skill["stability_pred"]
        )
        skill_rho, skill_det = compute_player_rank_spearman(
            stability_split,
            skill_stab_source,
            frame,
            rank_col="player_rank",
            player_col="player_id",
        )
        dual_stab_source = _stability_score_series(
            frame, stability_idx, dual_variants[variant]["stability_score"]
        )
        dual_rho, dual_det = compute_player_rank_spearman(
            stability_split,
            dual_stab_source,
            frame,
            rank_col="player_rank",
            player_col="player_id",
        )
        head_rank_diag[variant] = {
            "skill_head": {
                "player_rank_spearman": skill_rho,
                "details": skill_det,
            },
            "dual_head": {
                "player_rank_spearman": dual_rho,
                "details": dual_det,
            },
        }
        print(
            f"[stage2.6] player_rank_spearman ({variant}): "
            f"skill={format_metric(skill_rho)} dual={format_metric(dual_rho)} "
            f"(role-adjusted skill={format_metric(skill_det.get('role_adjusted'))}, "
            f"dual={format_metric(dual_det.get('role_adjusted'))})"
        )

    # --- Stability cohort diagnostics ------------------------------------
    rows_stab = stability_split.rows
    stab_role = (
        frame.iloc[rows_stab["row_index"].to_numpy()]["position"].astype(str)
        if "position" in frame.columns
        else pd.Series(["__MISSING__"] * len(rows_stab))
    )
    stab_tier_label = (
        frame.iloc[rows_stab["row_index"].to_numpy()]["tier_label"].astype(str)
        if "tier_label" in frame.columns
        else pd.Series(["UNKNOWN"] * len(rows_stab))
    )
    stab_tier_numeric = (
        pd.to_numeric(
            frame.iloc[rows_stab["row_index"].to_numpy()]["tier_numeric"],
            errors="coerce",
        )
        if "tier_numeric" in frame.columns
        else pd.Series(np.nan, index=rows_stab.index)
    )
    cohort = pd.DataFrame(
        {
            "player_id": rows_stab["player_id"].to_numpy(),
            "position": stab_role.to_numpy(),
            "tier_label": stab_tier_label.to_numpy(),
            "tier_numeric": stab_tier_numeric.to_numpy(),
        }
    )
    cohort_players = cohort.groupby("player_id", sort=False).agg(
        position=("position", lambda s: s.mode().iloc[0]),
        tier_label=("tier_label", lambda s: s.mode().iloc[0]),
        tier_numeric=("tier_numeric", "median"),
        n_games=("position", "size"),
    )
    stability_cohort_diag = {
        "n_players": int(len(cohort_players)),
        "n_rows": int(len(rows_stab)),
        "tier_label_counts": {
            str(k): int(v)
            for k, v in cohort_players["tier_label"]
            .value_counts()
            .sort_index()
            .items()
        },
        "tier_numeric_counts": {
            str(k): int(v)
            for k, v in cohort_players["tier_numeric"]
            .value_counts()
            .sort_index()
            .items()
        },
        "position_counts": {
            str(k): int(v)
            for k, v in cohort_players["position"].value_counts().sort_index().items()
        },
        "tier_position_crosstab": {
            str(tier): {
                str(role): int(count)
                for role, count in row.items()
                if count > 0
            }
            for tier, row in pd.crosstab(
                cohort_players["tier_label"], cohort_players["position"]
            ).iterrows()
        },
        "players_with_multiple_tiers_in_stability": int(
            (
                cohort.groupby("player_id")["tier_numeric"].nunique(dropna=True)
                > 1
            ).sum()
        ),
    }

    # --- Track and log all four runs --------------------------------------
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
        win_prob: np.ndarray | None,
        stability_scores: pd.Series,
        feature_importance: pd.DataFrame | None,
        artifacts: dict[str, Any],
        config: dict[str, Any],
        note: str,
        details: dict[str, Any],
        extra_figures: list[Path] | None = None,
    ) -> Any:
        test_pred = eval_df.copy()
        test_pred["score"] = np.asarray(scores, dtype=float)
        if win_prob is not None:
            test_pred["win_prob"] = np.asarray(win_prob, dtype=float)
        artifacts = dict(artifacts)
        artifacts.setdefault("predictions_test.parquet", test_pred)
        artifacts.setdefault("split_summary.json", split.summary())
        stab_pred = pd.DataFrame(
            {
                "score_stability": stability_scores.to_numpy(dtype=float),
                "match_id": frame["match_id"].to_numpy(),
                "player_id": frame["player_id"].to_numpy(),
            }
        )
        if "cohort" in frame.columns:
            stab_pred["cohort"] = frame["cohort"].to_numpy()
        artifacts.setdefault("stability_predictions.parquet", stab_pred)
        if feature_importance is not None:
            artifacts.setdefault("feature_importance.csv", feature_importance)
        fi_top = (
            _fi_top(feature_importance, 20)
            if feature_importance is not None
            else None
        )
        run = harness.run(
            model_name=model_name,
            eval_df=test_pred,
            scores=test_pred["score"].to_numpy(dtype=float),
            win_prob=(
                test_pred["win_prob"].to_numpy(dtype=float)
                if win_prob is not None
                else None
            ),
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
            stability_scores=stability_scores,
            stability_min_matches=stability_min_matches,
            cohort_col="cohort",
            cohort_value="stability",
            stability_time_col="game_start_timestamp",
            train_match_ids=train_match_ids,
            details=details,
        )
        print(_scores_metrics_line(model_name, run.result.metrics))
        print(
            f"[{model_name}] player_rank_spearman="
            f"{format_metric(run.result.details.get('player_rank_spearman'))} "
            f"by_role={run.result.details.get('player_rank_spearman_by_role')} "
            f"role_adjusted={format_metric(run.result.details.get('player_rank_spearman_role_adjusted'))}"
        )
        if run.run_info is not None:
            print(f"[{model_name}] report: {run.run_info.report_rel}")
        return run

    results: dict[str, Any] = {}
    # Log skill heads first
    for variant, skill in skill_variants.items():
        model_name = f"stage26_skill_{variant}"
        stability_scores = _stability_score_series(
            frame, stability_idx, skill["stability_pred"]
        )
        details = {
            "stage": f"2.6_skill_{variant}",
            "skill_feature_variant": variant,
            "skill_head_features": skill["feature_cols"],
            "n_skill_features": len(skill["feature_cols"]),
            "afk_train_filter": afk_info,
            "role_z_info": role_z_info,
            "timeline_features": list(TIMELINE_EARLY_FEATURES),
            "timeline_minute_range": [1, 15],
            "prediction_source": (
                "final_model_fitted_on_train_only_scored_out_of_sample"
            ),
            "support_jg_roam": "role-scoped copies are 0 for non SUPPORT/JUNGLE",
            "player_rank_spearman_skill_head": head_rank_diag[variant][
                "skill_head"
            ]["player_rank_spearman"],
            "player_rank_spearman_skill_head_details": head_rank_diag[variant][
                "skill_head"
            ]["details"],
            "player_rank_spearman_dual_head": head_rank_diag[variant][
                "dual_head"
            ]["player_rank_spearman"],
            "player_rank_spearman_dual_head_details": head_rank_diag[variant][
                "dual_head"
            ]["details"],
        }
        results[model_name] = _log_run(
            model_name=model_name,
            model_type=(
                "skill_head_lightgbm_regressor"
                if variant == "baseline"
                else "skill_head_v26_timeline_role_z"
            ),
            model_obj=skill["pipe"],
            eval_df=frame.iloc[test_idx],
            scores=skill["test_pred"],
            win_prob=None,
            stability_scores=stability_scores,
            feature_importance=skill["fi"],
            artifacts={
                "skill_head_feature_importance.csv": skill["fi"],
                "skill_head_top20.csv": _fi_top(skill["fi"], 20),
            },
            config={
                "experiment_name": EXPERIMENT_NAME,
                "model_name": model_name,
                "model_type": "lightgbm_regressor",
                "target": "tier_numeric (1..10, target only, never in X)",
                "feature_variant": variant,
                "features": {
                    "resolved_columns": skill["feature_cols"],
                    "resolved_numeric": skill["numeric_cols"],
                    "resolved_categorical": list(SKILL_HEAD_CATEGORICAL),
                },
                "timeline": {
                    "source": "timeline_frames.parquet",
                    "minute_min": 1,
                    "minute_max": 15,
                    "features": list(TIMELINE_EARLY_FEATURES),
                },
                "role_z": role_z_info,
                "afk_train_filter": afk_info,
                "split": {
                    "method": "pinned_eval_set",
                    "seed": split_seed,
                    "summary": split.summary(),
                },
            },
            note=(
                "Stage 2.6 Skill Head baseline (Stage 2.5 features, AFK-clean train)"
                if variant == "baseline"
                else "Stage 2.6 Skill Head enhanced: pre-15m timeline features + role Z-scores (AFK-clean train)"
            ),
            details=details,
        )

    # Log dual heads
    for variant, dual in dual_variants.items():
        model_name = f"stage26_dual_head_{variant}"
        skill = skill_variants[variant]
        stability_scores = _stability_score_series(
            frame, stability_idx, dual["stability_score"]
        )
        details = {
            "stage": f"2.6_dual_head_{variant}",
            "skill_feature_variant": variant,
            "selected_alpha_impact": dual["selected_alpha"],
            "selected_alpha_skill": float(1.0 - dual["selected_alpha"]),
            "alpha_selection_criterion": dual["selection_criterion"],
            "alpha_selection_pareto_feasible": dual["pareto_feasible"],
            "alpha_search": dual["alpha_rows"],
            "skill_head_features": skill["feature_cols"],
            "impact_head_features": model2b_features,
            "afk_train_filter": afk_info,
            "role_z_info": role_z_info,
            "timeline_features": list(TIMELINE_EARLY_FEATURES),
            "timeline_minute_range": [1, 15],
            "player_rank_spearman_skill_head": head_rank_diag[variant][
                "skill_head"
            ]["player_rank_spearman"],
            "player_rank_spearman_skill_head_details": head_rank_diag[variant][
                "skill_head"
            ]["details"],
            "player_rank_spearman_dual_head": head_rank_diag[variant][
                "dual_head"
            ]["player_rank_spearman"],
            "player_rank_spearman_dual_head_details": head_rank_diag[variant][
                "dual_head"
            ]["details"],
            "head_player_rank_spearman": head_rank_diag[variant],
            "residualization_oof_r2": {
                target: float(
                    1.0
                    - np.nanvar(
                        train_residuals[residualizer.residual_name(target)]
                    )
                    / max(
                        np.nanvar(
                            frame.iloc[train_idx][target].to_numpy(dtype=float)
                        ),
                        1e-12,
                    )
                )
                for target in DEFAULT_RESIDUAL_TARGETS
                if target in frame.columns
            },
        }
        results[model_name] = _log_run(
            model_name=model_name,
            model_type=f"dual_head_skill_impact_v26_{variant}",
            model_obj={
                "impact_head": pipe_impact,
                "skill_head": skill["pipe"],
                "calibrator": dual["calibrator"],
                "selected_alpha_impact": dual["selected_alpha"],
                "impact_stats": dual["impact_stats"],
                "skill_stats": dual["skill_stats"],
            },
            eval_df=frame.iloc[test_idx],
            scores=dual["test_score"],
            win_prob=dual["test_prob"],
            stability_scores=stability_scores,
            feature_importance=None,
            artifacts={
                "alpha_search.csv": pd.DataFrame(dual["alpha_rows"]),
                "skill_head_feature_importance.csv": skill["fi"],
                "skill_head_top20.csv": _fi_top(skill["fi"], 20),
                "impact_head_feature_importance.csv": fi_impact,
                "impact_head_top20.csv": _fi_top(fi_impact, 20),
            },
            config={
                "experiment_name": EXPERIMENT_NAME,
                "model_name": model_name,
                "model_type": "dual_head_skill_impact",
                "impact_head": {
                    "model": "early-clean residual-xG LightGBM",
                    "features": model2b_features,
                },
                "skill_head": {
                    "model": "LightGBMRegressor",
                    "target": "tier_numeric (1..10, target only, never in X)",
                    "features": skill["feature_cols"],
                    "variant": variant,
                },
                "combination": {
                    "alpha_grid": list(ALPHA_GRID),
                    "selected_alpha_impact": dual["selected_alpha"],
                    "selected_alpha_skill": float(1.0 - dual["selected_alpha"]),
                    "selection_metric": dual["selection_criterion"],
                    "min_val_win_roc_auc": MIN_VAL_WIN_AUC,
                    "win_calibration": "Platt LogisticRegression fitted on train OOF combined score only",
                },
                "timeline": {
                    "source": "timeline_frames.parquet",
                    "minute_min": 1,
                    "minute_max": 15,
                    "features": list(TIMELINE_EARLY_FEATURES),
                },
                "role_z": role_z_info,
                "afk_train_filter": afk_info,
                "split": {
                    "method": "pinned_eval_set",
                    "seed": split_seed,
                    "summary": split.summary(),
                },
            },
            note=(
                f"Stage 2.6 Dual-Head ({variant} skill head, AFK-clean train): "
                f"alpha_impact={dual['selected_alpha']}"
            ),
            details=details,
        )

    # --- Figures ----------------------------------------------------------
    if make_plots:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for variant, skill in skill_variants.items():
            fi = _fi_top(skill["fi"], 20)
            if fi.empty:
                continue
            try:
                plot_top_features(
                    fi,
                    FIGURES_DIR / f"stage26_skill_{variant}_top20_features.png",
                    top_n=20,
                    title=f"Stage 2.6 Skill Head ({variant}) — top 20 features (gain)",
                    value_label=fi.attrs.get("importance_label")
                    or "feature importance",
                )
            except Exception as exc:  # pragma: no cover
                warnings.warn(f"Stage 2.6 feature plot skipped: {exc}")
        try:
            board = load_leaderboard(LEADERBOARD_PATH)
            real = board[
                ~board["data_source"]
                .astype(str)
                .str.contains("SYNTHETIC", case=False, na=False)
            ]
            preferred_experiments = {
                "00_cpi_benchmark",
                "02b_stage2_5_20k_and_ebm",
                EXPERIMENT_NAME,
            }
            preferred = real[real["experiment_name"].isin(preferred_experiments)]
            wanted_order = [
                "benchmark_0_cpi_heuristic",
                "stage25_dual_head_skill_impact",
                "stage26_skill_baseline",
                "stage26_skill_enhanced",
                "stage26_dual_head_baseline",
                "stage26_dual_head_enhanced",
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
                    FIGURES_DIR / "leaderboard_comparison_stage2_6.png",
                    metrics=[
                        "win_roc_auc",
                        "rank_spearman",
                        "adjacent_tier_auc",
                        "split_half_r",
                        "on_role_split_half_r",
                        "within_player_win_auc",
                        "within_player_on_role_win_auc",
                        "within_player_score_std",
                        "teammate_corr",
                        "within_tier_teammate_corr",
                    ],
                    title="Stage 2.6: Skill Head timeline + role Z vs Stage 2.5",
                    subtitle=(
                        "Pinned Eval Set unchanged (1000 test matches, 151 stability players). "
                        "AFK matches excluded from train only; clean test slice in details."
                    ),
                )
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Stage 2.6 leaderboard comparison plot skipped: {exc}")

    # --- Summary JSON -----------------------------------------------------
    comparison_rows = []
    for model_name, run in results.items():
        row = _metric_row(model_name, run)
        row["test_no_afk_metrics"] = (
            run.result.details.get("test_no_afk", {}) or {}
        ).get("metrics", {})
        row["player_rank_spearman_by_role_details"] = (
            (run.result.details.get("player_rank_spearman_details") or {}).get(
                "by_role", {}
            )
        )
        comparison_rows.append(row)
    summary_payload = {
        "timestamp": utc_now_iso(),
        "experiment_name": EXPERIMENT_NAME,
        "pinned_eval_path": str(PINNED_PATH.relative_to(ROOT)).replace("\\", "/"),
        "pinned_split_summary": split.summary(),
        "disjoint_check": disjoint_summary,
        "seed": split_seed,
        "stability_min_matches": int(stability_min_matches),
        "afk_train_filter": afk_info,
        "stability_cohort_diagnostics": stability_cohort_diag,
        "feature_regimes": {
            "skill_baseline_features": baseline_skill_features,
            "skill_enhanced_features": enhanced_skill_features,
            "timeline_early_features": list(TIMELINE_EARLY_FEATURES),
            "stage26_timeline_numeric": list(STAGE26_TIMELINE_NUMERIC),
            "role_z_base_columns": list(STAGE26_ROLE_Z_BASE),
            "role_z_features": list(ROLE_Z_FEATURES),
            "timeline_minute_range": [1, 15],
            "early_clean_excluded": sorted(EARLY_CLEAN_EXCLUDE),
        },
        "role_z_stats": role_z_info,
        "head_player_rank_spearman": head_rank_diag,
        "comparison": comparison_rows,
        "runs": {
            model_name: {
                "run_id": run.run_id,
                "metrics": dict(run.result.metrics),
                "details": {
                    "player_rank_spearman": run.result.details.get(
                        "player_rank_spearman"
                    ),
                    "player_rank_spearman_details": run.result.details.get(
                        "player_rank_spearman_details"
                    ),
                    "player_rank_spearman_by_role": run.result.details.get(
                        "player_rank_spearman_by_role"
                    ),
                    "player_rank_spearman_role_adjusted": run.result.details.get(
                        "player_rank_spearman_role_adjusted"
                    ),
                    "player_rank_spearman_skill_head": run.result.details.get(
                        "player_rank_spearman_skill_head"
                    ),
                    "player_rank_spearman_dual_head": run.result.details.get(
                        "player_rank_spearman_dual_head"
                    ),
                    "player_rank_spearman_skill_head_details": run.result.details.get(
                        "player_rank_spearman_skill_head_details"
                    ),
                    "player_rank_spearman_dual_head_details": run.result.details.get(
                        "player_rank_spearman_dual_head_details"
                    ),
                    "stability_diagnostics": run.result.details.get(
                        "stability_diagnostics"
                    ),
                    "test_no_afk": run.result.details.get("test_no_afk"),
                },
                "report_path": run.run_info.report_rel if run.run_info else "",
            }
            for model_name, run in results.items()
        },
    }
    write_json(SUMMARY_PATH, summary_payload)
    return {
        "results": results,
        "summary": summary_payload,
        "role_z_info": role_z_info,
        "afk_info": afk_info,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None, help="Path to player_match.parquet")
    parser.add_argument(
        "--timeline",
        type=str,
        default=None,
        help="Path to timeline_frames.parquet (defaults to data/timeline_frames.parquet)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    parser.add_argument(
        "--include-afk-train",
        action="store_true",
        help="Do NOT exclude matches with had_afk_teammate from train (default: exclude)",
    )
    args = parser.parse_args(argv)
    output = run_experiment(
        data_path=args.data,
        timeline_path=args.timeline,
        seed=args.seed,
        make_plots=not args.no_plots,
        exclude_afk_train=not args.include_afk_train,
    )
    board = load_leaderboard(LEADERBOARD_PATH)
    cols = [
        "model_name",
        "win_roc_auc",
        "rank_spearman",
        "adjacent_tier_auc",
        "split_half_r",
        "teammate_corr",
        "within_tier_teammate_corr",
    ]
    present = [c for c in cols if c in board.columns]
    for name in output["results"]:
        sub = board[board["model_name"] == name]
        if not sub.empty:
            print(sub[present].tail(1).to_string(index=False))
    print(f"Summary written to {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
