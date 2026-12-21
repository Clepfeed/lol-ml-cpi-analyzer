#!/usr/bin/env python
"""One-command baseline pipeline ("из коробки").

1. Loads ``data/player_match.parquet`` if present (otherwise generates and
   clearly labels the synthetic demo ``data/demo_player_match.parquet``).
2. Builds the strict match-level train / val / test split (GroupShuffleSplit by
   ``match_id`` + StratifiedGroupKFold) and verifies group disjointness.
3. Evaluates Benchmark #0 — the current heuristic CPI v2.0 copied from
   ``lol-match-analytics/dashboard/cpi.py`` (Platt calibration fitted on train
   only) — through the unified Validation Harness.
4. Runs experiment ``01_baseline_logreg_lgbm.py`` (LogisticRegression +
   LightGBM) on the same split and features.
5. Writes ``reports/leaderboard.csv``, ``reports/figures/{experiment}/…``,
   ``experiments/{run_id}_{model}/…`` and appends rows to
   ``docs/EXPERIMENTS_LOG.md``.

Usage:
    python run_baseline.py
    python run_baseline.py --data path/to/player_match.parquet
    python run_baseline.py --heuristic-only
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import format_metric
from src.config import load_config, set_seed
from src.cpi_heuristic import score_cpi_dataframe
from src.data import data_source_label, ensure_canonical, load_player_match
from src.evaluator import (
    HarnessRunResult,
    ValidationHarness,
    load_leaderboard,
)
from src.plotting import plot_leaderboard_comparison, plot_timeline_template
from src.splits import (
    DEFAULT_MIN_TRAIN_MATCHES,
    DEFAULT_PINNED_EVAL_PATH,
    DEFAULT_STABILITY_MIN_MATCHES,
    DEFAULT_STABILITY_MIN_PLAYERS,
    DEFAULT_TEST_MATCHES,
    DEFAULT_VAL_MATCHES,
    GroupSplit,
    MissingCohortError,
    PinnedSplit,
    assert_group_disjoint,
    assert_pinned_disjoint,
    make_group_splits,
    make_pinned_splits,
    make_pinned_stability_eval,
    make_stability_eval,
)
from src.tracker import ExperimentTracker

CONFIG_PATH = ROOT / "configs" / "00_cpi_benchmark.yaml"
LEADERBOARD_PATH = ROOT / "reports" / "leaderboard.csv"
EXPERIMENT_01_DIR = ROOT / "reports" / "figures" / "01_baseline_logreg_lgbm"


def _note_with_data(note: str, df: pd.DataFrame) -> str:
    label = data_source_label(df)
    suffix = f" | data={label}"
    if df.attrs.get("is_demo"):
        suffix += " — SYNTHETIC DEMO, not real results"
    return (note or "").strip() + suffix


def run_cpi_benchmark(
    df: pd.DataFrame,
    split: GroupSplit | PinnedSplit,
    cfg: dict[str, Any],
    *,
    seed: int,
    tracker: ExperimentTracker,
    harness: ValidationHarness,
    make_plots: bool = True,
) -> HarnessRunResult:
    """Evaluate the copied heuristic CPI as Benchmark #0."""
    df = ensure_canonical(df)
    experiment_name = str(cfg.get("experiment_name") or "00_cpi_benchmark")
    model_name = str(cfg.get("model_name") or "benchmark_0_cpi_heuristic")
    model_type = str(cfg.get("model_type") or "heuristic_benchmark")
    split_cfg = dict(cfg.get("split") or {})
    cal_cfg = dict(cfg.get("calibration") or {})
    stability_cfg = dict(cfg.get("stability") or {})
    teammate_cfg = dict(cfg.get("teammate") or {})
    target = str(split_cfg.get("target_col") or "win")

    # --- CPI score for every row (heuristic, deterministic) ----------------
    cpi_scores = score_cpi_dataframe(df)
    cpi_values = cpi_scores.to_numpy(dtype=float)
    valid_cpi = np.isfinite(cpi_values)
    if valid_cpi.sum() == 0:
        raise ValueError(
            "CPI heuristic returned no valid scores: check duration_seconds/queue_id/position columns"
        )
    if valid_cpi.sum() < len(df):
        warnings.warn(
            f"CPI returned NaN for {int((~valid_cpi).sum())} rows (remakes/unsupported queues)."
        )

    # --- Platt scaling: calibrator is fitted on TRAIN rows only ------------
    win_prob_all = np.full(len(df), np.nan, dtype=float)
    calibrator: LogisticRegression | None = None
    calib_details: dict[str, Any] = {
        "method": "platt_logistic_regression",
        "C": float(cal_cfg.get("C", 1.0)),
        "fitted_on": "train",
        "fitted": False,
    }
    if target in df.columns:
        y_all = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
        train_idx = np.asarray(split.train_idx, dtype=int)
        x_train = cpi_values[train_idx]
        y_train = y_all[train_idx]
        valid_train = np.isfinite(x_train) & np.isfinite(y_train)
        y_train_bin = (y_train[valid_train] > 0.5).astype(int)
        if valid_train.sum() >= 2 and len(np.unique(y_train_bin)) == 2:
            calibrator = LogisticRegression(
                C=float(cal_cfg.get("C", 1.0)), max_iter=1000, solver="lbfgs"
            )
            calibrator.fit(x_train[valid_train].reshape(-1, 1), y_train_bin)
            # Imputation statistic for the calibrator is computed on TRAIN only.
            median_fill = float(np.nanmedian(x_train[valid_train]))
            filled = np.where(valid_cpi, cpi_values, median_fill)
            proba = calibrator.predict_proba(filled.reshape(-1, 1))
            classes = list(calibrator.classes_)
            pos = classes.index(1) if 1 in classes else len(classes) - 1
            win_prob_all = np.where(valid_cpi, proba[:, pos], np.nan)
            calib_details.update(
                {
                    "fitted": True,
                    "coef": float(np.ravel(calibrator.coef_)[0]),
                    "intercept": float(np.ravel(calibrator.intercept_)[0]),
                    "n_train_rows": int(valid_train.sum()),
                }
            )
        else:
            warnings.warn("Could not fit Platt calibrator (missing/degenerate train target).")
    else:
        warnings.warn(f"Target column '{target}' missing; win_prob metrics will be empty.")

    # --- test predictions --------------------------------------------------
    test_idx = np.asarray(split.test_idx, dtype=int)
    test_pred = df.iloc[test_idx].copy()
    test_pred["score"] = cpi_values[test_idx]
    test_pred["win_prob"] = win_prob_all[test_idx]

    # --- stability cohort (deterministic heuristic -> evaluate on full data)
    # On the frozen Pinned Eval Set only the pinned stability matches are used
    # (strictly isolated from train/val/test); on the legacy group split the
    # full stability cohort is evaluated.
    pinned_split = isinstance(split, PinnedSplit) or str(
        (getattr(split, "meta", {}) or {}).get("method") or ""
    ) == "pinned_eval_set"
    stability_min_matches = int(stability_cfg.get("min_matches", 25))
    try:
        if pinned_split:
            stability_min_matches = int(
                (split.meta.get("targets") or {}).get(
                    "stability_min_matches", DEFAULT_STABILITY_MIN_MATCHES
                )
            )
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
        warnings.warn(f"Stability cohort unavailable for CPI: {exc}")
        stability_split = None
    if stability_split is not None and stability_split.rows.empty:
        warnings.warn("Stability cohort is empty for CPI; split_half metrics will be missing.")
        stability_split = None

    workspace_root = Path(getattr(harness, "root", ROOT))
    figure_dir = workspace_root / "reports" / "figures" / experiment_name
    timeline_path: Path | None = None
    if make_plots:
        timeline_path = plot_timeline_template(figure_dir / "timeline_template.png")

    resolved_config = copy.deepcopy(cfg)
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
        "is_demo": bool(df.attrs.get("is_demo", False)),
    }
    resolved_config["calibration"]["fitted"] = calib_details
    resolved_config["stability"] = {
        **stability_cfg,
        "min_matches": stability_min_matches,
        "prediction_source": "deterministic_heuristic_full_cohort",
        "pinned_matches": int(split.meta.get("n_stability_matches", 0))
        if pinned_split
        else None,
    }

    cpi_artifact = pd.DataFrame(
        {
            "match_id": df["match_id"].to_numpy() if "match_id" in df.columns else None,
            "player_id": df["player_id"].to_numpy() if "player_id" in df.columns else None,
            "cpi": cpi_values,
            "win_prob": win_prob_all,
        }
    )
    rank_col_cfg = split_cfg.get("rank_col")
    rank_col = rank_col_cfg if rank_col_cfg in df.columns else None
    group_col = str(split_cfg.get("group_col") or "match_id")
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

    run = harness.run(
        model_name=model_name,
        eval_df=test_pred,
        scores=test_pred["score"].to_numpy(dtype=float),
        win_prob=test_pred["win_prob"].to_numpy(dtype=float)
        if calibrator is not None
        else None,
        model_type=model_type,
        experiment_name=experiment_name,
        note=_note_with_data(str(cfg.get("note") or ""), df),
        config=resolved_config,
        tracker=tracker,
        model=calibrator,
        artifacts={
            "predictions_test.parquet": test_pred,
            "cpi_scores_all.parquet": cpi_artifact,
            "split_summary.json": split.summary(),
            "calibration.json": calib_details,
        },
        extra_figures=[timeline_path] if timeline_path is not None else None,
        feature_importance=None,
        make_plots=make_plots,
        plot_title="Benchmark #0 — CPI v2.0",
        split_seed=seed,
        data_source=data_source_label(df),
        dataset_tag=dataset_tag,
        **counts,
        stability_split=stability_split,
        stability_df=df,
        stability_scores=cpi_scores,
        stability_min_matches=stability_min_matches,
        train_match_ids=df.iloc[split.train_idx]["match_id"].astype(str).unique()
        if pinned_split and "match_id" in df.columns
        else None,
        cohort_col=stability_cfg.get("cohort_col"),
        cohort_value=stability_cfg.get("cohort_value", "stability"),
        stability_time_col=stability_cfg.get("time_col", "game_start_timestamp"),
        n_teammates=int(teammate_cfg.get("n_teammates", 4)),
        teammate_seed=int(teammate_cfg.get("seed", seed)),
        rank_col=rank_col,
        details={
            "cpi_valid_rows": int(valid_cpi.sum()),
            "cpi_nan_rows": int((~valid_cpi).sum()),
            "calibration": calib_details,
            "model_family": "heuristic_cpi_v2",
            "stability_prediction_source": "deterministic_heuristic_full_cohort",
        },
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


def _load_experiment_01_module():
    script_path = ROOT / "01_baseline_logreg_lgbm.py"
    spec = importlib.util.spec_from_file_location("baseline_01_logreg_lgbm", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["baseline_01_logreg_lgbm"] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=str, default=None, help="Path to player_match.parquet")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument("--regenerate-demo", action="store_true", help="Regenerate synthetic demo data")
    parser.add_argument("--heuristic-only", action="store_true", help="Only Benchmark #0 (CPI)")
    parser.add_argument("--skip-lgbm", action="store_true", help="Skip LightGBM in experiment 01")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    parser.add_argument(
        "--split",
        choices=["auto", "pinned", "group"],
        default="auto",
        help=(
            "auto: use the frozen Pinned Eval Set when configs/pinned_eval_ids.json "
            "exists, otherwise the legacy seed group split; pinned: require pinned "
            "eval set; group: legacy make_group_splits"
        ),
    )
    parser.add_argument(
        "--pinned-path",
        type=str,
        default=str(DEFAULT_PINNED_EVAL_PATH),
        help="Path to configs/pinned_eval_ids.json",
    )
    args = parser.parse_args(argv)

    cfg = load_config(CONFIG_PATH)
    split_cfg = dict(cfg.get("split") or {})
    seed = int(args.seed if args.seed is not None else split_cfg.get("seed", 42))
    set_seed(seed)

    df = load_player_match(args.data, regenerate_demo=args.regenerate_demo)
    source_label = data_source_label(df)
    print(f"Data: {source_label} | rows={len(df)} | cols={len(df.columns)}")
    if "match_id" in df.columns:
        print(f"Matches: {df['match_id'].nunique()} | Players: {df['player_id'].nunique() if 'player_id' in df.columns else 'n/a'}")
    if df.attrs.get("is_demo"):
        print(
            "WARNING: using SYNTHETIC DEMO data. Put the real player_match.parquet "
            "into data/ (or pass --data) for real metrics."
        )

    pinned_path = Path(args.pinned_path)
    use_pinned = args.split == "pinned" or (
        args.split == "auto" and pinned_path.exists()
    )
    if use_pinned:
        split = make_pinned_splits(
            df,
            pinned_path=pinned_path,
            seed=seed,
            test_matches=DEFAULT_TEST_MATCHES,
            val_matches=DEFAULT_VAL_MATCHES,
            min_train_matches=DEFAULT_MIN_TRAIN_MATCHES,
            stability_min_matches=DEFAULT_STABILITY_MIN_MATCHES,
            stability_min_players=DEFAULT_STABILITY_MIN_PLAYERS,
            group_col=split_cfg.get("group_col", "match_id"),
        )
        disjoint_info = assert_pinned_disjoint(
            split, df, group_col=split_cfg.get("group_col", "match_id")
        )
        print(
            "Split (Pinned Eval Set, frozen "
            f"{pinned_path.name}): "
            f"train={split.meta['n_train_matches']}m/{len(split.train_idx)}r, "
            f"val={split.meta['n_val_matches']}m/{len(split.val_idx)}r, "
            f"test={split.meta['n_test_matches']}m/{len(split.test_idx)}r, "
            f"stability={split.meta['n_stability_matches']}m/"
            f"{len(split.stability_idx)}r "
            f"(players={split.meta['n_stability_players']}) | "
            f"overlap check: OK ({disjoint_info['n_test_groups']} test matches isolated, "
            f"stability leaks={0 if split.meta.get('n_stability_matches', 0) else 'n/a'})"
        )
    else:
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
        disjoint_info = assert_group_disjoint(
            split, df, group_col=split_cfg.get("group_col", "match_id")
        )
        print(
            "Split (strict match_id groups): "
            f"train={split.meta['n_train_groups']}m/{len(split.train_idx)}r, "
            f"val={split.meta['n_val_groups']}m/{len(split.val_idx)}r, "
            f"test={split.meta['n_test_groups']}m/{len(split.test_idx)}r | "
            f"overlap check: OK ({disjoint_info['n_test_groups']} test matches isolated)"
        )

    tracker = ExperimentTracker(workspace_root=ROOT)
    harness = ValidationHarness(
        workspace_root=ROOT,
        leaderboard_path=LEADERBOARD_PATH,
        seed=seed,
        data_source=source_label,
        tracker=tracker,
    )

    # Benchmark #0: heuristic CPI
    run_cpi_benchmark(
        df,
        split,
        cfg,
        seed=seed,
        tracker=tracker,
        harness=harness,
        make_plots=not args.no_plots,
    )

    comparison_dir = ROOT / "reports" / "figures" / str(cfg.get("experiment_name") or "00_cpi_benchmark")
    if not args.heuristic_only:
        module = _load_experiment_01_module()
        exp_result = module.run_experiment(
            df=df,
            split=split,
            seed=seed,
            run_lgbm=not args.skip_lgbm,
            tracker=tracker,
            harness=harness,
            make_plots=not args.no_plots,
        )
        comparison_dir = exp_result["figure_dir"]

    if not args.no_plots and LEADERBOARD_PATH.exists():
        try:
            plot_leaderboard_comparison(
                load_leaderboard(LEADERBOARD_PATH),
                comparison_dir / "leaderboard_comparison.png",
            )
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Leaderboard comparison plot skipped: {exc}")

    print("\n=== Leaderboard (reports/leaderboard.csv) ===")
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
        "teacher_fidelity_r2",
    ]
    print(board[[c for c in cols if c in board.columns]].to_string(index=False))
    print(f"\nFigures: {comparison_dir}")
    print(f"Experiments log: {ROOT / 'docs' / 'EXPERIMENTS_LOG.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
