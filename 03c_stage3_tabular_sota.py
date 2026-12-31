#!/usr/bin/env python
"""Stage 3C: Tabular SOTA benchmarks for the Skill Head.

Trains the Stage 2.6 Skill Head target (``tier_numeric``, target only, never a
feature) on two flat feature regimes:

* ``Skill Head enhanced`` (Stage 2.6: execution features + pre-15m timeline
  features + train-fitted role Z-scores) with **TabM**
  (``pytabkit`` if importable, otherwise the bundled pure-PyTorch
  ``TabMLite`` = BatchEnsemble + PLE + periodic embeddings);
* ``clean_individual`` features with TabM-Lite;
* a fast **TabPFN** regressor on a stratified sample of up to 5 000 train rows
  for an honest comparison against LightGBM (Stage 2.6) and TabM.

All rows go through ``ValidationHarness`` on the unchanged Pinned Eval Set.
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import format_metric, utc_now_iso, write_json
from src.config import set_seed
from src.data import data_source_label, load_player_match
from src.evaluator import ValidationHarness, load_leaderboard
from src.features import (
    CLEAN_INDIVIDUAL_CATEGORICAL,
    CLEAN_INDIVIDUAL_FEATURES,
    CLEAN_INDIVIDUAL_NUMERIC,
    SKILL_HEAD_CATEGORICAL,
    STAGE26_SKILL_HEAD_FEATURES,
    STAGE26_SKILL_HEAD_NUMERIC,
    build_preprocessor,
    prepare_feature_frame,
    stage3_macro_feature_names,
)
from src.tracker import ExperimentTracker

from src.models_nn.stage3_common import (
    STAGE3_EXPERIMENT_NAME,
    build_prediction_records,
    build_stage3_frame,
    compute_val_metrics,
    make_smoke_subset,
    make_stage3_split,
    make_stage3_stability_split,
    register_manifest,
    run_player_harness,
    save_predictions,
    stage3_artifacts_dir,
)
from src.models_nn.tabm_lite import TabMLiteRegressor, fit_tabm_regressor


def _resolve_data_paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.data_dir:
        ddir = Path(args.data_dir).expanduser().resolve()
    elif os.environ.get("STAGE3_DATA_DIR"):
        ddir = Path(os.environ["STAGE3_DATA_DIR"]).expanduser().resolve()
    else:
        ddir = ROOT / "data"
    paths = {
        "player_match": ddir / "player_match.parquet",
        "match_10p": ddir / "match_10p.parquet",
        "frames": ddir / "timeline_frames.parquet",
        "events": ddir / "timeline_events.parquet",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Stage 3C requires real data files. Missing:\n  "
            + "\n  ".join(missing)
            + "\nPass --data-dir or set STAGE3_DATA_DIR."
        )
    return paths


def _stratified_sample_indices(y: np.ndarray, max_rows: int, seed: int = 42) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n <= int(max_rows):
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(int(seed))
    # Stratify by rounded tier buckets (target values are 1..10 ranks).
    rounded = np.round(y)
    if len(np.unique(rounded)) <= 1:
        return np.sort(rng.choice(n, size=int(max_rows), replace=False))
    base, idx = np.unique(rounded, return_inverse=True)
    chosen: list[int] = []
    # Proportional allocation with deterministic rounding.
    counts = np.bincount(idx, minlength=len(base))
    quotas = np.floor(counts / float(n) * int(max_rows)).astype(int)
    for k in range(len(base)):
        pool = np.flatnonzero(idx == k)
        take = min(int(quotas[k]), len(pool))
        if take > 0:
            chosen.extend(rng.choice(pool, size=take, replace=False).tolist())
    remainder = int(max_rows) - len(chosen)
    if remainder > 0:
        remaining_pool = np.setdiff1d(np.arange(n), np.asarray(chosen, dtype=int), assume_unique=False)
        if len(remaining_pool) > 0:
            extra = rng.choice(remaining_pool, size=min(remainder, len(remaining_pool)), replace=False)
            chosen.extend(extra.tolist())
    return np.sort(np.asarray(chosen[: int(max_rows)], dtype=int))


def try_fit_tabpfn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: dict[str, np.ndarray],
    *,
    max_rows: int = 5000,
    seed: int = 42,
    device: str = "auto",
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Fast TabPFN regression on a stratified train sample (<= max_rows)."""
    info: dict[str, Any] = {
        "available": False,
        "used": False,
        "error": None,
        "max_rows": int(max_rows),
        "rows_total": int(len(y_train)),
        "rows_sampled": 0,
        "device": device,
    }
    t0 = time.time()
    try:
        from tabpfn import TabPFNRegressor  # type: ignore
    except Exception as exc:
        info["error"] = f"import failed: {type(exc).__name__}: {exc}"
        return None, info
    info["available"] = True
    sample_idx = _stratified_sample_indices(np.asarray(y_train, dtype=float), int(max_rows), seed)
    x_s = np.asarray(X_train, dtype=np.float32)[sample_idx]
    y_s = np.asarray(y_train, dtype=float)[sample_idx]
    info["rows_sampled"] = int(len(sample_idx))
    dev = device
    if str(dev).lower() == "auto":
        try:
            import torch

            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            dev = "cpu"
    info["device"] = dev
    model = None
    errors: list[str] = []
    for extra in ({"device": dev}, {"device": dev, "ignore_pretraining_limits": True}, {}):
        try:
            sig = inspect.signature(TabPFNRegressor)
            kwargs = {k: v for k, v in extra.items() if k in sig.parameters}
            model = TabPFNRegressor(**kwargs)
            break
        except Exception as exc:
            errors.append(f"init {extra}: {type(exc).__name__}: {exc}")
    if model is None:
        info["error"] = "; ".join(errors) or "could not instantiate TabPFNRegressor"
        return None, info
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(x_s, y_s)
        preds: dict[str, np.ndarray] = {}
        for name, X in X_eval.items():
            X = np.asarray(X, dtype=np.float32)
            chunks: list[np.ndarray] = []
            for start in range(0, len(X), 2048):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = model.predict(X[start : start + 2048])
                chunks.append(np.asarray(p, dtype=float).reshape(-1))
            preds[name] = np.concatenate(chunks) if chunks else np.zeros(0, dtype=float)
        info["used"] = True
        info["seconds"] = float(time.time() - t0)
        return preds, info
    except Exception as exc:
        info["error"] = f"fit/predict failed: {type(exc).__name__}: {exc}"
        info["seconds"] = float(time.time() - t0)
        return None, info


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(int(args.seed))
    paths = _resolve_data_paths(args)
    smoke = bool(args.smoke)
    out_root = Path(tempfile.mkdtemp(prefix="stage3_03c_smoke_")) if smoke else ROOT
    artifacts_dir = stage3_artifacts_dir(out_root)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if smoke:
        print(f"[03c] SMOKE mode: outputs in {out_root} (leaderboard untouched)")

    df = load_player_match(paths["player_match"])
    split, split_seed, stability_min_matches, split_info = make_stage3_split(
        df, ROOT, exclude_afk_train=True
    )
    print("[03c] building Stage 2.6 feature frame...")
    frame = build_stage3_frame(df, paths["frames"], split, exclude_afk_train=True)
    stability_split = make_stage3_stability_split(
        frame, split, min_matches=stability_min_matches
    )
    indices = {
        "train": np.asarray(split.train_idx, dtype=int),
        "val": np.asarray(split.val_idx, dtype=int),
        "test": np.asarray(split.test_idx, dtype=int),
        "stability": stability_split.rows["row_index"].to_numpy(dtype=int),
    }
    stability_min_eff = int(stability_min_matches)
    if smoke:
        frame, split, stability_split, smoke_indices = make_smoke_subset(
            frame, split, stability_split, seed=int(args.seed)
        )
        indices = {
            "train": smoke_indices["train"],
            "val": smoke_indices["val"],
            "test": smoke_indices["test"],
            "stability": stability_split.rows["row_index"].to_numpy(dtype=int),
        }
        stability_min_eff = 1
    train_idx, val_idx, test_idx, stab_idx = (
        indices["train"],
        indices["val"],
        indices["test"],
        indices["stability"],
    )
    y_skill = pd.to_numeric(frame["_skill_target"], errors="coerce").astype(float)
    print(
        f"[03c] split rows: train={len(train_idx)} val={len(val_idx)} "
        f"test={len(test_idx)} stability={len(stab_idx)}; target mean={y_skill.iloc[train_idx].mean():.2f}"
    )

    tracker = ExperimentTracker(workspace_root=out_root)
    harness = ValidationHarness(
        workspace_root=out_root,
        leaderboard_path=out_root / "reports" / "leaderboard.csv",
        seed=split_seed,
        data_source=data_source_label(frame),
        tracker=tracker,
    )
    summary: dict[str, Any] = {"timestamp": utc_now_iso(), "smoke": smoke, "models": {}}

    def _log_skill_model(
        *,
        model_name: str,
        model_type: str,
        note: str,
        preds: dict[str, np.ndarray],
        config: dict[str, Any],
        details: dict[str, Any],
        feature_importance: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        val_metrics = compute_val_metrics(model_name, frame, val_idx, preds["val"], win_prob=None)
        records = build_prediction_records(
            frame,
            model_name,
            {"train": train_idx, "val": val_idx, "test": test_idx, "stability": stab_idx},
            {k: preds[k] for k in ("train", "val", "test", "stability")},
        )
        save_predictions(out_root, model_name, records)
        run = run_player_harness(
            harness,
            model_name=model_name,
            model_type=model_type,
            frame=frame,
            split=split,
            stability_split=stability_split,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
            stability_idx=stab_idx,
            scores={k: preds[k] for k in ("val", "test", "stability")},
            win_prob=None,
            note=note,
            config=config,
            details=details,
            artifacts={"feature_importance.csv": feature_importance} if feature_importance is not None else None,
            model_obj=None,
            feature_importance=feature_importance,
            make_plots=not args.no_plots,
            dataset_tag="demo" if frame.attrs.get("is_demo") else "snap_20k",
            stability_min_matches=stability_min_eff,
        )
        m = run.result.metrics
        wt_corr = m.get("within_tier_teammate_corr")
        honesty_ok = wt_corr is not None and abs(float(wt_corr)) <= 0.15
        if not honesty_ok:
            warnings.warn(
                f"[03c] {model_name}: within_tier_teammate_corr={wt_corr} exceeds 0.15 target"
            )
        print(
            f"[{model_name}] rank_rho={format_metric(m.get('rank_spearman'))} "
            f"adj_auc={format_metric(m.get('adjacent_tier_auc'))} "
            f"split_half_r={format_metric(m.get('split_half_r'))} "
            f"within_tier={format_metric(wt_corr)} "
            f"(<=0.15: {honesty_ok}) "
            f"player_rank={format_metric(run.result.details.get('player_rank_spearman'))}"
        )
        register_manifest(
            out_root,
            model_name,
            {
                "family": "skill",
                "script": "03c_stage3_tabular_sota.py",
                "model_type": model_type,
                "score_col": "score",
                "val_metrics": val_metrics,
                "test_metrics": run.result.metrics,
                "within_tier_teammate_corr_target_0_15": bool(honesty_ok),
                "stability_details": {
                    "player_rank_spearman": run.result.details.get("player_rank_spearman"),
                    "within_player_win_auc": run.result.metrics.get("within_player_win_auc"),
                    "on_role_split_half_r": run.result.metrics.get("on_role_split_half_r"),
                },
                "run_id": run.run_id,
                "experiment_dir": run.leaderboard_row.get("experiment_dir"),
                "backend": details.get("backend"),
                "config": config,
            },
        )
        return {"run": run, "val_metrics": val_metrics, "within_tier_target_ok": bool(honesty_ok)}

    # --- Feature matrices -------------------------------------------------
    macro_cols = [c for c in stage3_macro_feature_names(frame) if c not in STAGE26_SKILL_HEAD_NUMERIC]
    enhanced_numeric = list(STAGE26_SKILL_HEAD_NUMERIC) + macro_cols
    enhanced_features = list(STAGE26_SKILL_HEAD_FEATURES) + macro_cols
    print(f"[03c] optional Stage 3 macro features present: {macro_cols}")
    regimes = {
        "enhanced": (enhanced_features, enhanced_numeric, list(SKILL_HEAD_CATEGORICAL)),
        "clean_individual": (list(CLEAN_INDIVIDUAL_FEATURES), list(CLEAN_INDIVIDUAL_NUMERIC), list(CLEAN_INDIVIDUAL_CATEGORICAL)),
    }
    X_dense: dict[str, dict[str, np.ndarray]] = {}
    X_frames: dict[str, pd.DataFrame] = {}
    preprocessors: dict[str, Any] = {}
    for regime, (features, numeric, categorical) in regimes.items():
        X = prepare_feature_frame(frame, features, categorical)
        prep = build_preprocessor(
            numeric,
            categorical,
            scale_numeric=True,
            add_missing_indicator=True,
            one_hot_min_frequency=30,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prep.fit(X.iloc[train_idx])
            train_x = np.asarray(prep.transform(X.iloc[train_idx]), dtype=np.float32)
        X_frames[regime] = X
        preprocessors[regime] = prep
        X_dense[regime] = {
            "train": train_x,
            "val": np.asarray(prep.transform(X.iloc[val_idx]), dtype=np.float32),
            "test": np.asarray(prep.transform(X.iloc[test_idx]), dtype=np.float32),
            "stability": np.asarray(prep.transform(X.iloc[stab_idx]), dtype=np.float32),
        }
        print(f"[03c] regime '{regime}': {len(features)} raw features -> {train_x.shape[1]} preprocessed columns")

    y_train = y_skill.iloc[train_idx].to_numpy(dtype=float)
    tabm_backend = str(args.tabm_backend or os.environ.get("STAGE3_TABM_BACKEND", "auto")).lower()
    if smoke:
        tabm_kwargs = dict(epochs=2, hidden_dim=32, n_members=4, batch_size=64)
    else:
        tabm_kwargs = dict(epochs=int(args.epochs or 25), hidden_dim=128, n_members=8, batch_size=1024)

    # =====================================================================
    # TabM on enhanced Skill Head features (pytabkit if available -> fallback)
    # =====================================================================
    print(f"\n[03c] fitting stage3_skill_tabm (backend={tabm_backend})...")
    model_enh, backend_used, backend_info = fit_tabm_regressor(
        X_dense["enhanced"]["train"],
        y_train,
        backend=tabm_backend,
        seed=int(args.seed),
        device=args.device,
        verbose=not smoke,
        **tabm_kwargs,
    )
    pred_enh = {
        split_name: np.asarray(model_enh.predict(X_dense["enhanced"][split_name]), dtype=float).reshape(-1)
        for split_name in ("train", "val", "test", "stability")
    }
    enh_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_skill_tabm",
        "model_type": "skill_head_tabm",
        "features": {
            "regime": "Skill Head enhanced (Stage 2.6)",
            "raw_features": regimes["enhanced"][0],
            "numeric": regimes["enhanced"][1],
            "categorical": regimes["enhanced"][2],
            "optional_macro_features_present": macro_cols,
            "target": "tier_numeric (target only, never in X)",
            "excluded": "team totals, outcome proxies, tier as feature",
        },
        "architecture": {
            "backend": backend_used,
            "pytabkit_info": backend_info.get("pytabkit"),
            "tabm_lite_info": backend_info.get("tabm_lite"),
            "components_when_lite": ["BatchEnsemble MLP", "Piecewise-Linear Embeddings", "Periodic sin/cos embeddings"],
        },
        "model": tabm_kwargs,
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    summary["models"]["stage3_skill_tabm"] = {
        "backend": backend_used,
        "backend_info": backend_info,
        **_log_skill_model(
            model_name="stage3_skill_tabm",
            model_type="skill_head_tabm",
            note=f"Stage 3C TabM Skill Head (enhanced features, backend={backend_used})",
            preds=pred_enh,
            config=enh_cfg,
            details={
                "stage": "3C_skill_tabm_enhanced",
                "backend": backend_used,
                "pytabkit_info": backend_info.get("pytabkit"),
                "afk_train_filter": split_info["afk_train_filter"],
                "feature_regime": "stage26_skill_head_enhanced",
            },
        ),
    }

    # =====================================================================
    # TabM-Lite on clean_individual features
    # =====================================================================
    clean_backend = "tabm_lite" if tabm_backend != "tabm_lite" else "tabm_lite"
    print(f"\n[03c] fitting stage3_skill_tabm_clean_individual (backend={clean_backend})...")
    model_clean, backend_clean, clean_info = fit_tabm_regressor(
        X_dense["clean_individual"]["train"],
        y_train,
        backend=clean_backend,
        seed=int(args.seed),
        device=args.device,
        verbose=not smoke,
        **tabm_kwargs,
    )
    pred_clean = {
        split_name: np.asarray(model_clean.predict(X_dense["clean_individual"][split_name]), dtype=float).reshape(-1)
        for split_name in ("train", "val", "test", "stability")
    }
    clean_cfg = {
        "experiment_name": STAGE3_EXPERIMENT_NAME,
        "model_name": "stage3_skill_tabm_clean_individual",
        "model_type": "skill_head_tabm_clean_individual",
        "features": {
            "regime": "clean_individual (Stage 2 full clean individual features)",
            "raw_features": regimes["clean_individual"][0],
            "numeric": regimes["clean_individual"][1],
            "categorical": regimes["clean_individual"][2],
            "target": "tier_numeric (target only, never in X)",
        },
        "architecture": {
            "backend": backend_clean,
            "tabm_lite_info": clean_info.get("tabm_lite"),
            "components_when_lite": ["BatchEnsemble MLP", "Piecewise-Linear Embeddings", "Periodic sin/cos embeddings"],
        },
        "model": tabm_kwargs,
        "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
    }
    summary["models"]["stage3_skill_tabm_clean_individual"] = {
        "backend": backend_clean,
        **_log_skill_model(
            model_name="stage3_skill_tabm_clean_individual",
            model_type="skill_head_tabm_clean_individual",
            note="Stage 3C TabM-Lite Skill Head on clean_individual features",
            preds=pred_clean,
            config=clean_cfg,
            details={
                "stage": "3C_skill_tabm_clean_individual",
                "backend": backend_clean,
                "afk_train_filter": split_info["afk_train_filter"],
                "feature_regime": "clean_individual",
            },
        ),
    }

    # =====================================================================
    # TabPFN (fast stratified sample <= 5000 train rows)
    # =====================================================================
    tabpfn_info: dict[str, Any] = {}
    if args.no_tabpfn:
        tabpfn_info = {"available": False, "used": False, "error": "disabled via --no-tabpfn"}
    else:
        print("\n[03c] fitting stage3_skill_tabpfn (TabPFN, <=5000 stratified train rows)...")
        tabpfn_preds, tabpfn_info = try_fit_tabpfn(
            X_dense["enhanced"]["train"],
            y_train,
            {
                "train": X_dense["enhanced"]["train"],
                "val": X_dense["enhanced"]["val"],
                "test": X_dense["enhanced"]["test"],
                "stability": X_dense["enhanced"]["stability"],
            },
            max_rows=int(args.tabpfn_max_rows or 5000),
            seed=int(args.seed),
            device=args.device,
        )
        if tabpfn_preds is None:
            warnings.warn(f"Stage 3C TabPFN skipped: {tabpfn_info.get('error')}")
            print(f"[03c] TabPFN unavailable/skipped: {tabpfn_info.get('error')}")
        else:
            tabpfn_cfg = {
                "experiment_name": STAGE3_EXPERIMENT_NAME,
                "model_name": "stage3_skill_tabpfn",
                "model_type": "skill_head_tabpfn",
                "features": {
                    "regime": "Skill Head enhanced (Stage 2.6)",
                    "raw_features": regimes["enhanced"][0],
                    "numeric": regimes["enhanced"][1],
                    "categorical": regimes["enhanced"][2],
                    "target": "tier_numeric (target only, never in X)",
                },
                "sampling": {
                    "method": "stratified by rounded tier target",
                    "max_rows": int(args.tabpfn_max_rows or 5000),
                    "rows_sampled": int(tabpfn_info.get("rows_sampled", 0)),
                    "rows_total": int(tabpfn_info.get("rows_total", 0)),
                    "seed": int(args.seed),
                },
                "model": {"backend": "tabpfn", "device": tabpfn_info.get("device")},
                "split": {"method": "pinned_eval_set", "seed": split_seed, "summary": split.summary(), "afk_train_filter": split_info["afk_train_filter"]},
            }
            summary["models"]["stage3_skill_tabpfn"] = {
                "tabpfn_info": tabpfn_info,
                **_log_skill_model(
                    model_name="stage3_skill_tabpfn",
                    model_type="skill_head_tabpfn",
                    note=f"Stage 3C TabPFN Skill Head on stratified {tabpfn_info.get('rows_sampled')} train rows",
                    preds=tabpfn_preds,
                    config=tabpfn_cfg,
                    details={
                        "stage": "3C_skill_tabpfn",
                        "backend": "tabpfn",
                        "tabpfn_info": tabpfn_info,
                        "afk_train_filter": split_info["afk_train_filter"],
                        "feature_regime": "stage26_skill_head_enhanced",
                    },
                ),
            }
    summary["tabpfn"] = tabpfn_info

    # Reference Stage 2.6 LightGBM comparison (from existing leaderboard, no retrain).
    try:
        board = load_leaderboard(ROOT / "reports" / "leaderboard.csv")
        real = board[~board["data_source"].astype(str).str.contains("SYNTHETIC", case=False, na=False)]
        ref_rows = {}
        for ref_name in ("stage26_skill_enhanced", "stage26_skill_baseline"):
            sub = real[real["model_name"] == ref_name]
            if not sub.empty:
                row = sub.iloc[0]
                ref_rows[ref_name] = {
                    k: (None if pd.isna(row.get(k)) else float(row.get(k)))
                    for k in ("win_roc_auc", "rank_spearman", "adjacent_tier_auc", "split_half_r", "within_tier_teammate_corr")
                }
        summary["reference_stage26_lightgbm"] = ref_rows
    except Exception:
        summary["reference_stage26_lightgbm"] = {}

    summary_path = out_root / "reports" / "stage3_03c_summary.json"
    write_json(summary_path, summary)
    print(f"[03c] done. Summary: {summary_path}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3C: TabM + TabPFN Skill Head benchmarks")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--tabm-backend", default=None, choices=["auto", "tabm_lite", "pytabkit"])
    p.add_argument("--tabpfn-max-rows", type=int, default=5000)
    p.add_argument("--no-tabpfn", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_experiment(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
