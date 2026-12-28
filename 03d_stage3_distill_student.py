#!/usr/bin/env python
"""Stage 3D: Unified Teacher + LUPI distillation into lightweight Students.

1. Pick the best unbiased graph (CF / Shapley) model, best Event-VAEP model
   and best Skill Head on ``val`` from the manifest written by 03a/03b/03c.
2. Combine them into ``stage3_teacher`` with val-only simplex weights under
   hard honesty controls (``within_tier_teammate_corr``,
   ``within_player_win_auc``, ``on_role_split_half_r``,
   ``player_rank_spearman``, ``split_half_r``).
3. Distill ``stage3_teacher`` (trained on train only; teacher labels on val are
   out-of-sample) into Students that see ONLY flat single-player columns:

   * ``stage3_student_ebm`` -- ``ExplainableBoostingRegressor`` + saved curves;
   * ``stage3_student_tiny_mlp`` -- 2-hidden-layer MLP exported to
     ``artifacts/student_tiny_mlp_weights.json`` with pure-NumPy inference.

Both Students are logged through ``ValidationHarness`` with
``teacher_scores=...`` so ``teacher_fidelity_r2`` and
``teacher_fidelity_spearman`` are populated in the leaderboard.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import format_metric, utc_now_iso, write_json
from src.config import set_seed
from src.data import data_source_label, load_player_match
from src.evaluator import ValidationHarness
from src.stage2 import fit_win_calibrator, predict_win_prob
from src.tracker import ExperimentTracker

from src.models_nn.stage3_common import (
    STAGE3_EXPERIMENT_NAME,
    build_prediction_records,
    build_stage3_frame,
    compute_val_metrics,
    load_manifest,
    load_predictions,
    make_stage3_split,
    make_stage3_stability_split,
    merge_on_split,
    register_manifest,
    run_player_harness,
    save_predictions,
    stage3_artifacts_dir,
    stage3_figures_dir,
)
from src.models_nn.student_mlp import (
    STUDENT_FEATURE_NAMES,
    benchmark_numpy_inference,
    build_student_features,
    predict_student_mlp_with_denorm,
    predict_tiny_mlp_numpy,
    train_tiny_mlp_student,
)
from src.models_nn.teacher import (
    DEFAULT_TEACHER_CONTROLS,
    blend_from_selected,
    calibrate_teacher_win_prob,
    extract_ebm_curves,
    predict_ebm,
    select_teacher_blend,
    train_ebm_student,
)


def _resolve_data_paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.data_dir:
        ddir = Path(args.data_dir).expanduser().resolve()
    elif os.environ.get("STAGE3_DATA_DIR"):
        ddir = Path(os.environ["STAGE3_DATA_DIR"]).expanduser().resolve()
    else:
        ddir = ROOT / "data"
    paths = {k: ddir / f"{k}.parquet" for k in ("player_match", "match_10p", "timeline_frames", "timeline_events")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Stage 3D requires real data files. Missing:\n  " + "\n  ".join(missing))
    return paths


def _safe(val: Any) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _composite_val(metrics: dict[str, Any]) -> float:
    parts = [
        _safe(metrics.get("rank_spearman")),
        _safe(metrics.get("adjacent_tier_auc")),
        _safe(metrics.get("win_roc_auc")),
    ]
    vals = [p for p in parts if p is not None]
    if not vals:
        return -np.inf
    return float(np.mean(vals))


def _load_entry_arrays(
    entry_name: str,
    entry: dict[str, Any],
    base_rows: pd.DataFrame,
) -> dict[str, np.ndarray]:
    pred_model = str(entry.get("predictions_model") or entry_name)
    preds = load_predictions(ROOT, pred_model)
    score_col = str(entry.get("score_col") or "score")
    if score_col not in preds.columns:
        raise KeyError(f"Manifest column '{score_col}' not found in predictions for {pred_model}")
    full = merge_on_split(base_rows, preds, score_col)
    out: dict[str, np.ndarray] = {}
    for split_name in ("val", "test", "stability"):
        mask = base_rows["split"].to_numpy() == split_name
        out[split_name] = full[mask]
    return out


def _plot_ebm_curves(curves: dict[str, Any], out_path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from src.plotting import INK, MUTED, PRIMARY, STYLE, VIOLET, _save

        terms = [t for t in curves.get("term_importances", []) if t.get("importance") is not None]
        if not terms:
            return None
        terms = terms[:15]
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
        ax0 = axes[0]
        names = [str(t["feature"])[:38] for t in terms][::-1]
        vals = [float(t["importance"]) for t in terms][::-1]
        ax0.barh(names, vals, color=PRIMARY, alpha=0.9)
        ax0.set_title("EBM Student — top term importances", loc="left", fontsize=11, fontweight="bold")
        ax0.set_xlabel("term importance")
        ax0.tick_params(axis="y", labelsize=8)
        ax1 = axes[1]
        main_curves = [c for c in curves.get("curves", []) if not c.get("is_interaction") and len(c.get("score", [])) > 1]
        # Show shape functions for the top-4 main-effect terms.
        top_names = [str(t["feature"]) for t in terms]
        selected = sorted(
            main_curves,
            key=lambda c: top_names.index(str(c["term"])) if str(c["term"]) in top_names else 10**6,
        )[:4]
        palette = [PRIMARY, VIOLET, "#10B981", "#F59E0B"]
        for i, c in enumerate(selected):
            x = np.asarray(c["x"], dtype=float)
            y = np.asarray(c["score"], dtype=float)
            if len(x) != len(y):
                x = np.arange(len(y), dtype=float)
            y = y - np.mean(y)
            ax1.plot(x, y, color=palette[i % len(palette)], linewidth=1.8, label=str(c["term"])[:30])
        if selected:
            ax1.legend(fontsize=8, loc="best")
            ax1.axhline(0.0, color=MUTED, linestyle="--", linewidth=1.0)
            ax1.set_title("EBM shape functions (centered, top terms)", loc="left", fontsize=11, fontweight="bold")
            ax1.set_xlabel("feature value")
            ax1.set_ylabel("contribution to teacher score")
        else:
            ax1.text(0.5, 0.5, "shape functions unavailable", ha="center", va="center", color=MUTED, transform=ax1.transAxes)
            ax1.set_axis_off()
        with plt.rc_context(STYLE):
            fig.tight_layout()
            return _save(fig, out_path)
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"EBM curves plot skipped: {exc}")
        return None


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(int(args.seed))
    paths = _resolve_data_paths(args)
    fig_dir = stage3_figures_dir(ROOT)
    fig_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = stage3_artifacts_dir(ROOT)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    df = load_player_match(paths["player_match"])
    split, split_seed, stability_min_matches, split_info = make_stage3_split(
        df, ROOT, exclude_afk_train=True
    )
    print("[03d] building Stage 2.6 feature frame...")
    frame = build_stage3_frame(df, paths["timeline_frames"], split, exclude_afk_train=True)
    stability_split = make_stage3_stability_split(frame, split, min_matches=stability_min_matches)
    train_idx = np.asarray(split.train_idx, dtype=int)
    val_idx = np.asarray(split.val_idx, dtype=int)
    test_idx = np.asarray(split.test_idx, dtype=int)
    stab_idx = stability_split.rows["row_index"].to_numpy(dtype=int)
    train_match_ids = frame.iloc[train_idx]["match_id"].astype(str).unique()
    print(f"[03d] split rows: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} stability={len(stab_idx)}")

    manifest = load_manifest(ROOT)
    models_manifest = manifest.get("models", {})
    if not models_manifest:
        raise RuntimeError(
            "Stage 3 manifest is empty. Run 03a_stage3_deep_vaep.py, 03b_stage3_graph_and_cf.py "
            "and 03c_stage3_tabular_sota.py (or the Colab notebook cells) first."
        )

    # Long base rows in stable order val -> test -> stability.
    base_rows = pd.concat(
        [
            frame.iloc[idx][["match_id", "player_id"]].assign(split=split_name)
            for split_name, idx in (("val", val_idx), ("test", test_idx), ("stability", stab_idx))
        ],
        ignore_index=True,
    )

    tracker = ExperimentTracker(workspace_root=ROOT)
    harness = ValidationHarness(
        workspace_root=ROOT,
        leaderboard_path=ROOT / "reports" / "leaderboard.csv",
        seed=split_seed,
        data_source=data_source_label(frame),
        tracker=tracker,
    )
    summary: dict[str, Any] = {
        "timestamp": utc_now_iso(),
        "component_selection": {},
        "models": {},
    }

    # ------------------------------------------------------------------
    # 1. Pick best component per family on val
    # ------------------------------------------------------------------
    component_arrays: dict[str, dict[str, np.ndarray]] = {}
    component_choice: dict[str, dict[str, Any]] = {}
    for family in ("graph", "vaep", "skill"):
        entries = {name: entry for name, entry in models_manifest.items() if entry.get("family") == family}
        if not entries:
            raise RuntimeError(f"No manifest models with family='{family}'. Run the corresponding 03 script first.")
        table: list[dict[str, Any]] = []
        loaded: dict[str, dict[str, np.ndarray]] = {}
        for name, entry in entries.items():
            try:
                arrays = _load_entry_arrays(name, entry, base_rows)
            except Exception as exc:
                warnings.warn(f"Could not load predictions for {name}: {exc}")
                continue
            loaded[name] = arrays
            val_metrics = compute_val_metrics(name, frame, val_idx, arrays["val"], win_prob=None)
            comp = _composite_val(val_metrics)
            wt = _safe(val_metrics.get("within_tier_teammate_corr"))
            honest = wt is not None and abs(wt) <= 0.5
            table.append(
                {
                    "model_name": name,
                    "score_col": entry.get("score_col"),
                    "val_metrics": val_metrics,
                    "composite": comp,
                    "val_honesty_ok": bool(honest),
                }
            )
            print(
                f"[03d] candidate {family}: {name} rank={format_metric(val_metrics.get('rank_spearman'))} "
                f"adj={format_metric(val_metrics.get('adjacent_tier_auc'))} "
                f"win={format_metric(val_metrics.get('win_roc_auc'))} "
                f"wt_corr={format_metric(wt)} composite={comp:.4f}"
            )
        if not table:
            raise RuntimeError(f"No loadable predictions for family='{family}'")
        feasible = [row for row in table if row["val_honesty_ok"]] or table
        best = max(feasible, key=lambda row: row["composite"])
        chosen = best["model_name"]
        component_choice[family] = {
            "model_name": chosen,
            "score_col": best["score_col"],
            "val_metrics": best["val_metrics"],
            "candidates": table,
        }
        component_arrays[family] = loaded[chosen]
        summary["component_selection"][family] = component_choice[family]
        print(f"[03d] selected {family} component: {chosen} (composite={best['composite']:.4f})")

    # ------------------------------------------------------------------
    # 2. Teacher blend on val with hard honesty controls
    # ------------------------------------------------------------------
    step = 0.25 if args.smoke else float(args.step)
    print(f"\n[03d] selecting teacher blend weights (simplex step={step})...")
    selected = select_teacher_blend(
        component_arrays,
        frame=frame,
        val_idx=val_idx,
        stability_idx=stab_idx,
        stability_split=stability_split,
        train_match_ids=train_match_ids,
        stability_min_matches=int(stability_min_matches),
        step=step,
        thresholds=DEFAULT_TEACHER_CONTROLS,
        verbose=True,
    )
    teacher_scores = selected["scores"]
    y_val_win = pd.to_numeric(frame.iloc[val_idx]["win"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # Calibrate teacher win probability on val (Platt), apply to test.
    calibrator = fit_win_calibrator(teacher_scores["val"], y_val_win)
    teacher_win_prob = {
        "val": predict_win_prob(calibrator, teacher_scores["val"]),
        "test": predict_win_prob(calibrator, teacher_scores["test"]),
    }
    teacher_val_metrics = compute_val_metrics(
        "stage3_teacher", frame, val_idx, teacher_scores["val"], win_prob=teacher_win_prob["val"]
    )
    teacher_preds = build_prediction_records(
        frame,
        "stage3_teacher",
        {"val": val_idx, "test": test_idx, "stability": stab_idx},
        {k: teacher_scores[k] for k in ("val", "test", "stability")},
        extra_columns={
            "teacher_score": {k: teacher_scores[k] for k in ("val", "test", "stability")},
            "score": {k: teacher_scores[k] for k in ("val", "test", "stability")},
            "win_prob": {
                "val": teacher_win_prob["val"],
                "test": teacher_win_prob["test"],
                "stability": np.full(len(stab_idx), 0.5),
            },
            **{
                f"component_{family}": {
                    k: component_arrays[family][k] for k in ("val", "test", "stability")
                }
                for family in ("graph", "vaep", "skill")
            },
        },
    )
    save_predictions(ROOT, "stage3_teacher", teacher_preds)
    teacher_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_teacher",
        "model_type": "teacher_blend_graph_vaep_skill",
        "components": {fam: component_choice[fam]["model_name"] for fam in ("graph", "vaep", "skill")},
        "component_score_cols": {fam: component_choice[fam]["score_col"] for fam in ("graph", "vaep", "skill")},
        "weights": selected["weights"],
        "z_stats_val": selected["z_stats"],
        "weight_search": {
            "grid_step": step,
            "criterion": "val composite = 0.4*rank_spearman + 0.4*adjacent_tier_auc + 0.2*win_auc with hard honesty controls",
            "controls": selected["thresholds"],
            "selected_controls": selected["selected_controls"],
            "n_candidates": len(selected["candidates"]),
        },
        "win_calibration": "Platt LogisticRegression fitted on val teacher score only",
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    teacher_details = {
        "stage": "3D_teacher",
        "component_models": teacher_cfg["components"],
        "weights": selected["weights"],
        "selected_metrics": selected["selected_metrics"],
        "selected_controls": selected["selected_controls"],
        "thresholds": selected["thresholds"],
        "afk_train_filter": split_info["afk_train_filter"],
        "honesty_controls": "within_tier_teammate_corr, within_player_win_auc, on_role_split_half_r, player_rank_spearman, split_half_r",
        "selection_uses_test": False,
    }
    torch_teacher_run = run_player_harness(
        harness,
        model_name="stage3_teacher",
        model_type="teacher_blend_graph_vaep_skill",
        frame=frame,
        split=split,
        stability_split=stability_split,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        stability_idx=stab_idx,
        scores={k: teacher_scores[k] for k in ("val", "test", "stability")},
        win_prob={"val": teacher_win_prob["val"], "test": teacher_win_prob["test"]},
        note=(
            "Stage 3D Teacher blend: "
            + " + ".join(f"{w:.2f}*{component_choice[fam]['model_name']}" for fam, w in selected["weights"].items())
        ),
        config=teacher_cfg,
        details=teacher_details,
        artifacts={
            "teacher_weight_search.csv": pd.DataFrame(selected["candidates"]),
            "teacher_weights.json": {"weights": selected["weights"], "z_stats": selected["z_stats"], "controls": selected["thresholds"]},
        },
        model_obj=None,
        make_plots=not args.no_plots,
        dataset_tag="demo" if frame.attrs.get("is_demo") else "snap_20k",
        stability_min_matches=int(stability_min_matches),
    )
    write_json(
        artifacts_dir / "teacher_selection.json",
        {
            "components": component_choice,
            "weights": selected["weights"],
            "z_stats": selected["z_stats"],
            "selected_metrics": selected["selected_metrics"],
            "selected_controls": selected["selected_controls"],
            "thresholds": selected["thresholds"],
            "candidates": selected["candidates"],
        },
    )
    register_manifest(
        ROOT,
        "stage3_teacher",
        {
            "family": "teacher",
            "script": "03d_stage3_distill_student.py",
            "model_type": "teacher_blend_graph_vaep_skill",
            "score_col": "teacher_score",
            "components": teacher_cfg["components"],
            "weights": selected["weights"],
            "val_metrics": teacher_val_metrics,
            "test_metrics": torch_teacher_run.result.metrics,
            "run_id": torch_teacher_run.run_id,
            "experiment_dir": torch_teacher_run.leaderboard_row.get("experiment_dir"),
            "config": teacher_cfg,
        },
    )
    tm = torch_teacher_run.result.metrics
    print(
        f"[stage3_teacher] win_auc={format_metric(tm.get('win_roc_auc'))} "
        f"rank_rho={format_metric(tm.get('rank_spearman'))} adj_auc={format_metric(tm.get('adjacent_tier_auc'))} "
        f"split_half_r={format_metric(tm.get('split_half_r'))} within_tier={format_metric(tm.get('within_tier_teammate_corr'))} "
        f"within_player_win_auc={format_metric(tm.get('within_player_win_auc'))} "
        f"on_role_half_r={format_metric(tm.get('on_role_split_half_r'))} "
        f"player_rank={format_metric(torch_teacher_run.result.details.get('player_rank_spearman'))}"
    )
    summary["models"]["stage3_teacher"] = {
        "run_id": torch_teacher_run.run_id,
        "metrics": torch_teacher_run.result.metrics,
        "details": {
            "player_rank_spearman": torch_teacher_run.result.details.get("player_rank_spearman"),
            "player_rank_spearman_role_adjusted": torch_teacher_run.result.details.get("player_rank_spearman_role_adjusted"),
        },
        "weights": selected["weights"],
        "components": teacher_cfg["components"],
        "selected_controls": selected["selected_controls"],
    }

    # ------------------------------------------------------------------
    # 3. Students: flat single-player features only
    # ------------------------------------------------------------------
    X_raw_all, feature_names = build_student_features(frame)
    X_distill = X_raw_all[val_idx]
    y_distill = np.asarray(teacher_scores["val"], dtype=float)
    X_val_student = X_distill
    X_test_student = X_raw_all[test_idx]
    X_stab_student = X_raw_all[stab_idx]
    teacher_by_split = {
        "val": teacher_scores["val"],
        "test": teacher_scores["test"],
        "stability": teacher_scores["stability"],
    }
    teacher_test_for_harness = {"test": teacher_scores["test"]}
    print(f"\n[03d] Student features: {len(feature_names)} flat per-player columns; distill rows (val) = {len(X_distill)}")

    # --- 3A. EBM Student -------------------------------------------------
    print("[03d] training stage3_student_ebm (ExplainableBoostingRegressor)...")
    ebm_overrides: dict[str, Any] = {}
    if args.smoke:
        ebm_overrides = {"max_rounds": 200, "outer_bags": 1, "interactions": 0}
    ebm_fit = train_ebm_student(X_distill, y_distill, feature_names, seed=int(args.seed), **ebm_overrides)
    ebm_model = ebm_fit["model"]
    ebm_median = ebm_fit["median"]
    ebm_curves = ebm_fit["curves"]
    ebm_curves_path = ROOT / "artifacts" / "stage3_student_ebm_curves.json"
    ebm_model_path = ROOT / "artifacts" / "stage3_student_ebm.joblib"
    write_json(ebm_curves_path, ebm_curves)
    joblib.dump({"model": ebm_model, "median": ebm_median, "feature_names": feature_names}, ebm_model_path)
    ebm_preds = {
        "val": predict_ebm(ebm_model, X_val_student, ebm_median),
        "test": predict_ebm(ebm_model, X_test_student, ebm_median),
        "stability": predict_ebm(ebm_model, X_stab_student, ebm_median),
    }
    ebm_cal = fit_win_calibrator(ebm_preds["val"], y_val_win)
    ebm_win_test = predict_win_prob(ebm_cal, ebm_preds["test"])
    ebm_win_val = predict_win_prob(ebm_cal, ebm_preds["val"])
    ebm_curve_fig = _plot_ebm_curves(ebm_curves, fig_dir / "stage3_student_ebm_curves.png")
    ebm_fi_rows = [
        {"feature": t["feature"], "importance": t["importance"]}
        for t in ebm_curves.get("term_importances", [])
        if t.get("importance") is not None
    ]
    ebm_fi = pd.DataFrame(ebm_fi_rows)
    if not ebm_fi.empty:
        ebm_fi = ebm_fi.sort_values("importance", ascending=False).reset_index(drop=True)
        ebm_fi.attrs["importance_label"] = "EBM term importance (Student)"
    ebm_val_metrics = compute_val_metrics("stage3_student_ebm", frame, val_idx, ebm_preds["val"], win_prob=ebm_win_val)
    ebm_preds_records = build_prediction_records(
        frame,
        "stage3_student_ebm",
        {"val": val_idx, "test": test_idx, "stability": stab_idx},
        ebm_preds,
        extra_columns={
            "win_prob": {
                "val": ebm_win_val,
                "test": ebm_win_test,
                "stability": np.full(len(stab_idx), 0.5),
            },
            "teacher_score": teacher_by_split,
        },
    )
    save_predictions(ROOT, "stage3_student_ebm", ebm_preds_records)
    ebm_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_student_ebm",
        "model_type": "student_ebm_explainable_boosting",
        "features": {
            "input": "flat single-player columns only (no teammates, no sequences, no graph)",
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "preprocessing": "median imputation fitted on distillation rows (val)",
        },
        "distillation": {
            "teacher": "stage3_teacher",
            "distill_rows": "val (5000 rows; out-of-sample teacher labels)",
            "target": "teacher_score",
            "loss": "EBM native regression loss (MSE-like)",
            "test_rows_used_for_training": False,
        },
        "model": {
            "class": "interpret.glassbox.ExplainableBoostingRegressor",
            "overrides": ebm_overrides,
            "curves_path": str(ebm_curves_path.relative_to(ROOT)).replace("\\", "/"),
            "model_path": str(ebm_model_path.relative_to(ROOT)).replace("\\", "/"),
        },
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    ebm_run = run_player_harness(
        harness,
        model_name="stage3_student_ebm",
        model_type="student_ebm_explainable_boosting",
        frame=frame,
        split=split,
        stability_split=stability_split,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        stability_idx=stab_idx,
        scores=ebm_preds,
        win_prob={"val": ebm_win_val, "test": ebm_win_test},
        teacher_scores=teacher_test_for_harness,
        note="Stage 3D Student EBM distilled from stage3_teacher on flat single-player columns (LUPI)",
        config=ebm_cfg,
        details={
            "stage": "3D_student_ebm",
            "teacher_model": "stage3_teacher",
            "distillation_rows": int(len(X_distill)),
            "curves_path": ebm_cfg["model"]["curves_path"],
            "afk_train_filter": split_info["afk_train_filter"],
        },
        artifacts={
            "stage3_student_ebm_curves.json": ebm_curves,
            "student_feature_names.json": feature_names,
        },
        model_obj=None,
        feature_importance=ebm_fi.head(20) if not ebm_fi.empty else None,
        extra_figures=[ebm_curve_fig] if ebm_curve_fig is not None else None,
        make_plots=not args.no_plots,
        dataset_tag="demo" if frame.attrs.get("is_demo") else "snap_20k",
        stability_min_matches=int(stability_min_matches),
    )
    em = ebm_run.result.metrics
    print(
        f"[stage3_student_ebm] teacher_fidelity_r2={format_metric(em.get('teacher_fidelity_r2'))} "
        f"teacher_fidelity_spearman={format_metric(em.get('teacher_fidelity_spearman'))} "
        f"rank_rho={format_metric(em.get('rank_spearman'))} "
        f"within_tier={format_metric(em.get('within_tier_teammate_corr'))}"
    )
    register_manifest(
        ROOT,
        "stage3_student_ebm",
        {
            "family": "student",
            "script": "03d_stage3_distill_student.py",
            "model_type": "student_ebm_explainable_boosting",
            "score_col": "score",
            "teacher_model": "stage3_teacher",
            "val_metrics": ebm_val_metrics,
            "test_metrics": ebm_run.result.metrics,
            "teacher_fidelity_r2": em.get("teacher_fidelity_r2"),
            "teacher_fidelity_spearman": em.get("teacher_fidelity_spearman"),
            "run_id": ebm_run.run_id,
            "experiment_dir": ebm_run.leaderboard_row.get("experiment_dir"),
            "curves_path": ebm_cfg["model"]["curves_path"],
            "config": ebm_cfg,
        },
    )
    summary["models"]["stage3_student_ebm"] = {
        "run_id": ebm_run.run_id,
        "metrics": ebm_run.result.metrics,
        "teacher_fidelity_r2": em.get("teacher_fidelity_r2"),
        "teacher_fidelity_spearman": em.get("teacher_fidelity_spearman"),
        "curves_figure": None if ebm_curve_fig is None else str(ebm_curve_fig.relative_to(ROOT)).replace("\\", "/"),
        "curves_path": ebm_cfg["model"]["curves_path"],
    }

    # --- 3B. Tiny MLP Student -------------------------------------------
    print("\n[03d] training stage3_student_tiny_mlp (2 hidden layers, exported JSON weights)...")
    mlp_epochs = 25 if args.smoke else int(args.mlp_epochs or 150)
    mlp_res = train_tiny_mlp_student(
        X_distill,
        y_distill,
        feature_names=feature_names,
        hidden_dims=(32, 16) if args.smoke else (64, 32),
        epochs=mlp_epochs,
        batch_size=128 if not args.smoke else 32,
        lr=1e-3,
        weight_decay=1e-4,
        seed=int(args.seed),
        device=args.device,
        verbose=not args.smoke,
    )
    mlp_params = mlp_res["params"]
    weights_path = ROOT / "artifacts" / "student_tiny_mlp_weights.json"
    write_json(weights_path, mlp_params)
    mlp_preds = {
        "val": predict_student_mlp_with_denorm(mlp_params, X_val_student),
        "test": predict_student_mlp_with_denorm(mlp_params, X_test_student),
        "stability": predict_student_mlp_with_denorm(mlp_params, X_stab_student),
    }
    mlp_cal = fit_win_calibrator(mlp_preds["val"], y_val_win)
    mlp_win_test = predict_win_prob(mlp_cal, mlp_preds["test"])
    mlp_win_val = predict_win_prob(mlp_cal, mlp_preds["val"])
    latency_ms = benchmark_numpy_inference(mlp_params, X_test_student[:1], repeats=200)
    print(f"[03d] student_tiny_mlp pure-NumPy single-player inference: {latency_ms:.4f} ms (< 1 ms: {latency_ms < 1.0})")
    mlp_val_metrics = compute_val_metrics(
        "stage3_student_tiny_mlp", frame, val_idx, mlp_preds["val"], win_prob=mlp_win_val
    )
    mlp_records = build_prediction_records(
        frame,
        "stage3_student_tiny_mlp",
        {"val": val_idx, "test": test_idx, "stability": stab_idx},
        mlp_preds,
        extra_columns={
            "win_prob": {
                "val": mlp_win_val,
                "test": mlp_win_test,
                "stability": np.full(len(stab_idx), 0.5),
            },
            "teacher_score": teacher_by_split,
        },
    )
    save_predictions(ROOT, "stage3_student_tiny_mlp", mlp_records)
    mlp_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_student_tiny_mlp",
        "model_type": "student_tiny_mlp_numpy_export",
        "features": {
            "input": "flat single-player columns only (no teammates, no sequences, no graph)",
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "preprocessing": "median impute + standardization fitted on distillation rows (val)",
        },
        "distillation": {
            "teacher": "stage3_teacher",
            "distill_rows": "val (5000 rows; out-of-sample teacher labels)",
            "target": "teacher_score",
            "loss": "MSE on standardized teacher score",
            "test_rows_used_for_training": False,
        },
        "model": {
            "layers": [len(feature_names), *(mlp_params["hidden_dims"]), 1],
            "activation": mlp_params["activation"],
            "weights_path": str(weights_path.relative_to(ROOT)).replace("\\", "/"),
            "numpy_inference_ms": float(latency_ms),
            "export_format": mlp_params.get("format"),
        },
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    mlp_run = run_player_harness(
        harness,
        model_name="stage3_student_tiny_mlp",
        model_type="student_tiny_mlp_numpy_export",
        frame=frame,
        split=split,
        stability_split=stability_split,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        stability_idx=stab_idx,
        scores=mlp_preds,
        win_prob={"val": mlp_win_val, "test": mlp_win_test},
        teacher_scores=teacher_test_for_harness,
        note="Stage 3D Student TinyMLP distilled from stage3_teacher; JSON weights + pure-NumPy inference",
        config=mlp_cfg,
        details={
            "stage": "3D_student_tiny_mlp",
            "teacher_model": "stage3_teacher",
            "distillation_rows": int(len(X_distill)),
            "weights_path": mlp_cfg["model"]["weights_path"],
            "numpy_inference_ms": float(latency_ms),
            "hidden_dims": list(mlp_params["hidden_dims"]),
            "best_val_mse_norm": mlp_res.get("best_val_mse_norm"),
            "afk_train_filter": split_info["afk_train_filter"],
        },
        artifacts={
            "student_tiny_mlp_weights.json": weights_path,
            "student_tiny_mlp_training_history.csv": pd.DataFrame(mlp_res["history"]),
        },
        model_obj=None,
        feature_importance=None,
        make_plots=not args.no_plots,
        dataset_tag="demo" if frame.attrs.get("is_demo") else "snap_20k",
        stability_min_matches=int(stability_min_matches),
    )
    mm = mlp_run.result.metrics
    print(
        f"[stage3_student_tiny_mlp] teacher_fidelity_r2={format_metric(mm.get('teacher_fidelity_r2'))} "
        f"teacher_fidelity_spearman={format_metric(mm.get('teacher_fidelity_spearman'))} "
        f"rank_rho={format_metric(mm.get('rank_spearman'))} "
        f"within_tier={format_metric(mm.get('within_tier_teammate_corr'))} "
        f"inference_ms={latency_ms:.4f}"
    )
    register_manifest(
        ROOT,
        "stage3_student_tiny_mlp",
        {
            "family": "student",
            "script": "03d_stage3_distill_student.py",
            "model_type": "student_tiny_mlp_numpy_export",
            "score_col": "score",
            "teacher_model": "stage3_teacher",
            "val_metrics": mlp_val_metrics,
            "test_metrics": mlp_run.result.metrics,
            "teacher_fidelity_r2": mm.get("teacher_fidelity_r2"),
            "teacher_fidelity_spearman": mm.get("teacher_fidelity_spearman"),
            "run_id": mlp_run.run_id,
            "experiment_dir": mlp_run.leaderboard_row.get("experiment_dir"),
            "weights_path": mlp_cfg["model"]["weights_path"],
            "numpy_inference_ms": float(latency_ms),
            "config": mlp_cfg,
        },
    )
    summary["models"]["stage3_student_tiny_mlp"] = {
        "run_id": mlp_run.run_id,
        "metrics": mlp_run.result.metrics,
        "teacher_fidelity_r2": mm.get("teacher_fidelity_r2"),
        "teacher_fidelity_spearman": mm.get("teacher_fidelity_spearman"),
        "weights_path": mlp_cfg["model"]["weights_path"],
        "numpy_inference_ms": float(latency_ms),
        "hidden_dims": list(mlp_params["hidden_dims"]),
    }

    summary["weights"] = selected["weights"]
    summary["teacher_components"] = teacher_cfg["components"]
    summary["controls"] = {
        "thresholds": selected["thresholds"],
        "selected": selected["selected_controls"],
        "selected_metrics": selected["selected_metrics"],
    }
    summary_path = ROOT / "reports" / "stage3_03d_summary.json"
    write_json(summary_path, summary)
    print(f"[03d] done. Summary: {summary_path}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3D: Teacher blend + Student distillation (EBM + TinyMLP)")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--step", type=float, default=0.2, help="Simplex weight grid step for teacher search")
    p.add_argument("--mlp-epochs", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="Reduced teacher grid / EBM rounds / MLP epochs (uses existing Stage 3 artifacts)")
    p.add_argument("--no-plots", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
