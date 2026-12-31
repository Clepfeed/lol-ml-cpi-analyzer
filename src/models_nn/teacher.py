"""Stage 3 Teacher blending, honesty controls, and Student distillation helpers.

Teacher score = convex combination of z-scored components on val:

* best CF / Shapley graph player impact;
* best Event / Deep VAEP player impact;
* best Skill Head (TabM / TabPFN).

Weights live on a simplex grid, are selected on ``val`` only, and are filtered
by hard honesty controls (``within_tier_teammate_corr``,
``within_player_win_auc``, ``on_role_split_half_r``, ``player_rank_spearman``,
``split_half_r``).  Students are distilled on out-of-sample ``val`` teacher
scores and evaluated on frozen ``test`` with ``teacher_scores`` passed to
``ValidationHarness`` (fills ``teacher_fidelity_r2`` / ``_spearman``).
"""

from __future__ import annotations

import warnings
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.evaluator import evaluate_predictions, compute_teacher_fidelity
from src.stage2 import fit_win_calibrator, predict_win_prob

from .stage3_common import stability_score_series


# ---------------------------------------------------------------------------
# Z-scoring / convex combinations
# ---------------------------------------------------------------------------


def fit_zscore(values: Sequence[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 1.0
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0
    return mean, std


def apply_zscore(values: Sequence[float] | np.ndarray, stats: tuple[float, float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    mean, std = stats
    return ((arr - mean) / (std if abs(std) > 1e-8 else 1.0)).astype(np.float32)


def simplex_grid(n_components: int, step: float = 0.2) -> list[tuple[float, ...]]:
    """All convex weight tuples on a grid with sum exactly 1."""
    step = float(step)
    if step <= 0 or step > 1:
        raise ValueError("step must be in (0, 1]")
    n_steps = int(round(1.0 / step))
    if abs(n_steps * step - 1.0) > 1e-6:
        raise ValueError("step must divide 1.0 (e.g. 0.2, 0.25, 0.5)")
    results: list[tuple[float, ...]] = []

    def _rec(prefix: list[int], remaining: int, slots: int) -> None:
        if slots == 1:
            results.append(tuple((v * step) for v in prefix + [remaining]))
            return
        for v in range(remaining + 1):
            _rec(prefix + [v], remaining - v, slots - 1)

    _rec([], n_steps, int(n_components))
    return results


# ---------------------------------------------------------------------------
# Candidate evaluation (val + stability controls only; never test)
# ---------------------------------------------------------------------------


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def evaluate_teacher_candidate(
    score_val: np.ndarray,
    score_stability: np.ndarray,
    *,
    frame: pd.DataFrame,
    val_idx: np.ndarray,
    stability_idx: np.ndarray,
    stability_split: Any,
    train_match_ids: Any,
    stability_min_matches: int = 25,
) -> dict[str, Any]:
    """Val ranking metrics + stability honesty controls for one candidate."""
    val_idx = np.asarray(val_idx, dtype=int)
    stability_idx = np.asarray(stability_idx, dtype=int)
    val_frame = frame.iloc[val_idx].copy().reset_index(drop=True)
    score_val = np.asarray(score_val, dtype=float)
    y_val = pd.to_numeric(val_frame["win"], errors="coerce").to_numpy(dtype=float)
    try:
        from sklearn.metrics import roc_auc_score

        if len(np.unique((y_val > 0.5).astype(int))) >= 2:
            val_win_auc = float(roc_auc_score((y_val > 0.5).astype(int), score_val))
        else:
            val_win_auc = None
    except Exception:
        val_win_auc = None

    stab_series = stability_score_series(frame, stability_idx, score_stability)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = evaluate_predictions(
                "teacher_candidate",
                val_frame,
                score_val,
                rank_col="player_rank",
                tier_col="tier_label",
                player_col="player_id",
                match_col="match_id",
                team_col="team_id",
                stability_split=stability_split,
                stability_df=frame,
                stability_scores=stab_series,
                stability_min_matches=int(stability_min_matches),
                cohort_col="cohort",
                cohort_value="stability",
                stability_time_col="game_start_timestamp",
                train_match_ids=train_match_ids,
            )
            metrics = dict(result.metrics)
            details = dict(result.details)
        except Exception:
            metrics = {}
            details = {}
    return {
        "val_win_auc": _safe_float(val_win_auc),
        "val_rank_spearman": _safe_float(metrics.get("rank_spearman")),
        "val_adjacent_tier_auc": _safe_float(metrics.get("adjacent_tier_auc")),
        "val_teammate_corr": _safe_float(metrics.get("teammate_corr")),
        "val_within_tier_teammate_corr": _safe_float(metrics.get("within_tier_teammate_corr")),
        "split_half_r": _safe_float(metrics.get("split_half_r")),
        "split_half_spearman": _safe_float(metrics.get("split_half_spearman")),
        "within_player_win_auc": _safe_float(metrics.get("within_player_win_auc")),
        "within_player_on_role_win_auc": _safe_float(metrics.get("within_player_on_role_win_auc")),
        "on_role_split_half_r": _safe_float(metrics.get("on_role_split_half_r")),
        "player_rank_spearman": _safe_float(details.get("player_rank_spearman")),
        "player_rank_spearman_role_adjusted": _safe_float(
            details.get("player_rank_spearman_role_adjusted")
        ),
    }


DEFAULT_TEACHER_CONTROLS: dict[str, float] = {
    "max_abs_within_tier_teammate_corr": 0.25,
    "min_within_player_win_auc": 0.80,
    "min_on_role_split_half_r": 0.80,
    "min_player_rank_spearman": 0.88,
    "min_rank_spearman": 0.55,
    "min_split_half_r": 0.70,
}

TEACHER_SCORE_CENTER: float = 56.0
TEACHER_SCORE_SCALE: float = 12.0
TEACHER_SCORE_CLIP: tuple[float, float] = (0.0, 100.0)


def check_teacher_controls(
    metrics: Mapping[str, Any], thresholds: Mapping[str, float] | None = None
) -> dict[str, Any]:
    th = dict(DEFAULT_TEACHER_CONTROLS)
    if thresholds:
        th.update({k: float(v) for k, v in thresholds.items()})
    checks: dict[str, bool] = {}
    wt = _safe_float(metrics.get("val_within_tier_teammate_corr"))
    checks["within_tier_teammate_corr"] = (
        wt is not None and abs(wt) <= th["max_abs_within_tier_teammate_corr"]
    )
    for key, threshold_key, op in (
        ("within_player_win_auc", "min_within_player_win_auc", "ge"),
        ("on_role_split_half_r", "min_on_role_split_half_r", "ge"),
        ("player_rank_spearman", "min_player_rank_spearman", "ge"),
        ("val_rank_spearman", "min_rank_spearman", "ge"),
        ("split_half_r", "min_split_half_r", "ge"),
    ):
        value = _safe_float(metrics.get(key))
        checks[key] = value is not None and value >= float(th[threshold_key])
    return {"checks": checks, "all_passed": bool(all(checks.values())), "pass_count": int(sum(checks.values())), "thresholds": th}


def fit_teacher_score_scaler(
    z_val: Any,
    *,
    center: float = TEACHER_SCORE_CENTER,
    scale: float = TEACHER_SCORE_SCALE,
) -> dict[str, float]:
    """Fit monotone 0..100 scaling (mean ~56) on val teacher z-scores."""
    mean, std = fit_zscore(z_val)
    return {
        "z_mean": float(mean),
        "z_std": float(std),
        "center": float(center),
        "scale": float(scale),
        "clip_min": float(TEACHER_SCORE_CLIP[0]),
        "clip_max": float(TEACHER_SCORE_CLIP[1]),
    }


def apply_teacher_score_scaler(values: Any, scaler: Mapping[str, float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    z = (arr - float(scaler["z_mean"])) / (float(scaler["z_std"]) if abs(float(scaler["z_std"])) > 1e-8 else 1.0)
    out = float(scaler["center"]) + float(scaler["scale"]) * z
    return np.clip(out, float(scaler["clip_min"]), float(scaler["clip_max"])).astype(np.float32)


_PARETO_MAX_KEYS: tuple[str, ...] = (
    "val_rank_spearman",
    "val_adjacent_tier_auc",
    "val_win_auc",
    "within_player_win_auc",
    "on_role_split_half_r",
    "player_rank_spearman",
    "split_half_r",
)


def compute_teacher_pareto_front(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Non-dominated weight candidates over the multi-objective metric vector.

    Objectives: maximize rank / adjacent-tier / win AUC / within-player win
    AUC / on-role split-half r / player-rank Spearman / split-half r and
    minimize ``|within_tier_teammate_corr|``.
    """
    def vec(row: Mapping[str, Any]) -> np.ndarray | None:
        wt = _safe_float(row.get("val_within_tier_teammate_corr"))
        vals = []
        for key in _PARETO_MAX_KEYS:
            v = _safe_float(row.get(key))
            if v is None:
                return None
            vals.append(v)
        if wt is None:
            return None
        vals.append(-abs(wt))
        return np.asarray(vals, dtype=float)

    vectors = [vec(r) for r in rows]
    front: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        vi = vectors[i]
        if vi is None:
            continue
        dominated = False
        for j, vj in enumerate(vectors):
            if i == j or vj is None:
                continue
            if np.all(vj >= vi - 1e-12) and np.any(vj > vi + 1e-12):
                dominated = True
                break
        if not dominated:
            front.append(dict(row))
    return front


def short_match_slice_metrics(
    frame: pd.DataFrame,
    idx: Any,
    scores: Any,
    *,
    max_duration_sec: float = 22.0 * 60.0,
    win_prob: Any = None,
) -> dict[str, Any]:
    """Evaluate a model on short matches only (``duration < 22m``)."""
    idx = np.asarray(idx, dtype=int)
    scores = np.asarray(scores, dtype=float)
    out: dict[str, Any] = {
        "definition": f"duration_seconds < {int(max_duration_sec)} (22m)",
        "n_rows": 0,
        "n_matches": 0,
        "mean_score": None,
        "score_std": None,
    }
    if "duration_seconds" not in frame.columns:
        out["reason"] = "missing_duration_seconds"
        return out
    dur = pd.to_numeric(
        frame.iloc[idx].get("duration_seconds"), errors="coerce"
    ).to_numpy(dtype=float)
    sel = np.isfinite(dur) & (dur < float(max_duration_sec))
    if not int(sel.sum()):
        out["reason"] = "no_short_matches"
        return out
    sub_idx = idx[sel]
    sub_scores = scores[sel]
    sub = frame.iloc[sub_idx].copy().reset_index(drop=True)
    out["n_rows"] = int(len(sub))
    out["n_matches"] = int(sub["match_id"].nunique()) if "match_id" in sub.columns else 0
    out["short_share_pct"] = float(100.0 * len(sub) / max(len(idx), 1))
    out["mean_score"] = _safe_float(float(np.mean(sub_scores)))
    out["score_std"] = _safe_float(float(np.std(sub_scores)))
    sub_win = None
    if win_prob is not None:
        wp = np.asarray(win_prob, dtype=float)
        if len(wp) == len(idx):
            sub_win = wp[sel]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = evaluate_predictions(
                "teacher_short_slice",
                sub,
                sub_scores,
                win_prob=sub_win,
                rank_col="player_rank",
                tier_col="tier_label",
                player_col="player_id",
                match_col="match_id",
                team_col="team_id",
                stability_min_matches=10_000,
                train_match_ids=None,
            )
            for key in (
                "win_roc_auc",
                "win_brier",
                "rank_spearman",
                "adjacent_tier_auc",
                "teammate_corr",
                "within_tier_teammate_corr",
            ):
                out[key] = _safe_float(result.metrics.get(key))
        except Exception as exc:
            out["reason"] = f"eval_failed: {type(exc).__name__}: {exc}"
    return out


def _composite(metrics: Mapping[str, Any]) -> float:
    parts = [
        _safe_float(metrics.get("val_rank_spearman")),
        _safe_float(metrics.get("val_adjacent_tier_auc")),
        _safe_float(metrics.get("val_win_auc")),
    ]
    vals = [p for p in parts if p is not None]
    if not vals:
        return -np.inf
    # Rank / adjacent-tier quality are primary; win AUC is a supporting term.
    weights = [0.4, 0.4, 0.2][: len(vals)]
    return float(np.average(vals, weights=weights))


def select_teacher_blend(
    components: Mapping[str, Mapping[str, np.ndarray]],
    *,
    frame: pd.DataFrame,
    val_idx: np.ndarray,
    stability_idx: np.ndarray,
    stability_split: Any,
    train_match_ids: Any,
    stability_min_matches: int = 25,
    step: float = 0.2,
    thresholds: Mapping[str, float] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Search convex weights on ``val`` with hard honesty controls.

    ``components`` maps component name -> {"val": array, "test": array,
    "stability": array}.  Only val/stability are used for selection; test
    scores are returned only for the chosen candidate.
    """
    names = list(components.keys())
    if not names:
        raise ValueError("components is empty")
    val_idx = np.asarray(val_idx, dtype=int)
    stability_idx = np.asarray(stability_idx, dtype=int)
    z_stats = {name: fit_zscore(components[name]["val"]) for name in names}
    z = {
        name: {
            split: apply_zscore(components[name][split], z_stats[name])
            for split in ("val", "test", "stability")
        }
        for name in names
    }
    grid = simplex_grid(len(names), step=step)
    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for weights in grid:
        score_val = sum(w * z[name]["val"] for w, name in zip(weights, names))
        score_stability = sum(w * z[name]["stability"] for w, name in zip(weights, names))
        metrics = evaluate_teacher_candidate(
            score_val,
            score_stability,
            frame=frame,
            val_idx=val_idx,
            stability_idx=stability_idx,
            stability_split=stability_split,
            train_match_ids=train_match_ids,
            stability_min_matches=stability_min_matches,
        )
        controls = check_teacher_controls(metrics, thresholds)
        row = {
            "weights": {name: float(w) for name, w in zip(names, weights)},
            "composite": _composite(metrics),
            **metrics,
            **{f"control_{k}": bool(v) for k, v in controls["checks"].items()},
            "controls_all_passed": controls["all_passed"],
            "controls_pass_count": controls["pass_count"],
        }
        rows.append(row)
        if verbose:
            w_text = ", ".join(f"{n}={w:.2f}" for n, w in zip(names, weights))
            print(
                f"[teacher] {w_text} | val rank={metrics['val_rank_spearman']} "
                f"adj={metrics['val_adjacent_tier_auc']} win_auc={metrics['val_win_auc']} "
                f"wt_corr={metrics['val_within_tier_teammate_corr']} "
                f"pass={controls['pass_count']}/5"
            )
        key = (controls["all_passed"], controls["pass_count"], row["composite"])
        if best is None or key > best["_key"]:
            best = {"_key": key, "weights": row["weights"], "metrics": metrics, "controls": controls, "row": row}
    assert best is not None
    weights = best["weights"]
    score_all = {
        split: sum(float(weights[name]) * z[name][split] for name in names)
        for split in ("val", "test", "stability")
    }
    pareto_front = compute_teacher_pareto_front(rows)
    if verbose:
        print(
            f"[teacher] selected weights={weights} controls_all_passed="
            f"{best['controls']['all_passed']} pass_count={best['controls']['pass_count']}/"
            f"{len(best['controls']['checks'])} pareto_front={len(pareto_front)}"
        )
    return {
        "component_names": names,
        "weights": weights,
        "z_stats": {name: {"mean": float(m), "std": float(s)} for name, (m, s) in z_stats.items()},
        "z_scored": z,
        "scores": score_all,
        "selected_metrics": best["metrics"],
        "selected_controls": best["controls"],
        "candidates": rows,
        "pareto_front": pareto_front,
        "thresholds": best["controls"]["thresholds"],
    }


def blend_from_selected(
    selected: Mapping[str, Any], components: Mapping[str, Mapping[str, np.ndarray]]
) -> dict[str, np.ndarray]:
    """Recompute scores for arbitrary split arrays with selected z/weights."""
    names = list(selected["component_names"])
    weights = selected["weights"]
    z_stats = selected["z_stats"]
    out: dict[str, np.ndarray] = {}
    splits = list(next(iter(components.values())).keys())
    for split in splits:
        out[split] = sum(
            float(weights[name])
            * apply_zscore(components[name][split], (float(z_stats[name]["mean"]), float(z_stats[name]["std"])))
            for name in names
        ).astype(np.float32)
    return out


def calibrate_teacher_win_prob(
    teacher_val_score: np.ndarray, y_val_win: np.ndarray, teacher_test_score: np.ndarray
) -> tuple[np.ndarray, Any]:
    calibrator = fit_win_calibrator(teacher_val_score, y_val_win)
    return predict_win_prob(calibrator, teacher_test_score), calibrator


# ---------------------------------------------------------------------------
# EBM Student helpers
# ---------------------------------------------------------------------------


def predict_ebm(ebm_model: Any, X_raw: np.ndarray, median: np.ndarray) -> np.ndarray:
    x = np.asarray(X_raw, dtype=np.float64)
    x = np.where(np.isnan(x), median[None, :], x)
    pred = ebm_model.predict(x)
    return np.asarray(pred, dtype=float).reshape(-1)


def make_ebm_regressor(seed: int = 42, **overrides: Any) -> Any:
    from interpret.glassbox import ExplainableBoostingRegressor

    kwargs: dict[str, Any] = {
        "random_state": int(seed),
        "max_bins": 64,
        "outer_bags": 2,
        "inner_bags": 0,
        "learning_rate": 0.04,
        "max_rounds": 1200,
        "early_stopping_rounds": 50,
        "validation_size": 0.15,
        "min_samples_leaf": 20,
        "interactions": 3,
        "max_interaction_bins": 16,
        "n_jobs": 1,
    }
    kwargs.update(overrides)
    return ExplainableBoostingRegressor(**kwargs)


def train_ebm_student(
    X_raw: np.ndarray, y: np.ndarray, feature_names: Sequence[str], *, seed: int = 42, **overrides: Any
) -> dict[str, Any]:
    """Fit ExplainableBoostingRegressor on median-imputed flat features."""
    x = np.asarray(X_raw, dtype=np.float64)
    med = np.nanmedian(x, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    x_filled = np.where(np.isnan(x), med[None, :], x)
    model = make_ebm_regressor(seed=seed, **overrides)
    model.fit(x_filled, np.asarray(y, dtype=float))
    curves = extract_ebm_curves(model, feature_names)
    return {"model": model, "median": med.astype(np.float32), "curves": curves}


def extract_ebm_curves(model: Any, feature_names: Sequence[str]) -> dict[str, Any]:
    """Extract global term importances and per-feature shape functions."""
    names_in = [str(x) for x in feature_names]
    term_names = list(getattr(model, "term_names_", []) or [])
    importances: list[float] = []
    try:
        imp = np.asarray(model.term_importances(), dtype=float).ravel()
        importances = [float(v) for v in imp]
    except Exception:
        try:
            imp = np.asarray(model.feature_importances_, dtype=float).ravel()
            importances = [float(v) for v in imp[: len(term_names)]]
        except Exception:
            importances = []
    term_rows: list[dict[str, Any]] = []
    for i, tname in enumerate(term_names):
        val = importances[i] if i < len(importances) else float("nan")
        display = names_in[i] if i < len(names_in) and tname.startswith("feature_") else tname
        term_rows.append({"term": tname, "feature": display, "importance": None if not np.isfinite(val) else val})
    term_rows.sort(key=lambda r: (-(r["importance"] if r["importance"] is not None else -1.0)))

    curves: list[dict[str, Any]] = []
    term_scores = getattr(model, "term_scores_", None)
    term_features = getattr(model, "term_features_", None)
    hist_edges = getattr(model, "histogram_edges_", None)
    if term_scores is not None and term_features is not None:
        for i, (feat_tuple, scores) in enumerate(zip(term_features, term_scores)):
            scores_arr = np.asarray(scores, dtype=float).ravel()
            feature_label = term_names[i] if i < len(term_names) else f"term_{i}"
            if i < len(names_in) and feature_label.startswith("feature_"):
                feature_label = names_in[i]
            x_vals: list[float] = []
            if len(tuple(feat_tuple)) == 1 and hist_edges is not None and i < len(term_names):
                # Main-effect term: align with input-feature histogram edges when possible.
                j = int(tuple(feat_tuple)[0])
                try:
                    edges = np.asarray(hist_edges[j], dtype=float)
                    if len(edges) >= len(scores_arr):
                        centers = 0.5 * (edges[:-1] + edges[1:])
                        if len(centers) == len(scores_arr):
                            x_vals = [float(x) for x in centers]
                        else:
                            x_vals = [float(x) for x in np.linspace(edges[0], edges[-1], len(scores_arr))]
                    else:
                        x_vals = [float(x) for x in edges[: len(scores_arr)]]
                except Exception:
                    x_vals = [float(x) for x in range(len(scores_arr))]
            else:
                x_vals = [float(x) for x in range(len(scores_arr))]
            curves.append(
                {
                    "term": feature_label,
                    "x": x_vals,
                    "score": [float(v) for v in scores_arr],
                    "is_interaction": len(tuple(feat_tuple)) > 1,
                }
            )
    return {"feature_names": names_in, "term_importances": term_rows, "curves": curves}


# ---------------------------------------------------------------------------
# Fidelity helper (direct, for tests/report)
# ---------------------------------------------------------------------------


def student_teacher_fidelity(student_scores: Any, teacher_scores: Any) -> dict[str, float | None]:
    return compute_teacher_fidelity(student_scores, teacher_scores)
