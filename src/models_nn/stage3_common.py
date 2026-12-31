"""Shared Stage 3 plumbing: frozen splits, AFK-clean train, harness logging.

All Stage 3 models use the frozen Stage 2.6 protocol:

* ``configs/pinned_eval_ids.json`` is read-only (never written here);
* ``train`` excludes every match where any player had
  ``had_afk_teammate == True``;
* ``val`` (500 matches), ``test`` (1 000 matches) and ``stability``
  (3 408 matches / 151 players) stay exactly as pinned.

Predictions for ``val`` / ``test`` / ``stability`` are stored per model in
``artifacts/stage3/preds_{model_name}.parquet`` so the Teacher/Student script
(``03d``) can combine models trained in separate processes (Colab cells).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.common import ML_LAB_ROOT, utc_now_iso, write_json
from src.data import data_source_label
from src.deconfound import build_stage2_feature_frame
from src.evaluator import ValidationHarness, evaluate_predictions
from src.features import (
    SKILL_HEAD_CATEGORICAL,
    STAGE26_ROLE_Z_BASE,
    assert_no_leaky_columns,
    assert_no_team_or_outcome_proxies,
    resolve_player_rank,
)
from src.role_features import add_role_z_features
from src.splits import (
    DEFAULT_STABILITY_MIN_MATCHES,
    PinnedSplit,
    StabilityEvalSplit,
    assert_pinned_disjoint,
    load_pinned_eval_ids,
    make_pinned_splits,
    make_pinned_stability_eval,
)
from src.timeline_features import add_timeline_early_features

STAGE3_EXPERIMENT_NAME = "03_stage3_neural"
STAGE3_FIGURE_SUBDIR = "03_stage3_neural"
ROLE_ORDER: tuple[str, ...] = ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")
ROLE_TO_INDEX: dict[str, int] = {role: i for i, role in enumerate(ROLE_ORDER)}
DEFAULT_DATA_PATH = Path("data")
REQUIRED_STAGE3_FILES: tuple[str, ...] = (
    "player_match.parquet",
    "match_10p.parquet",
    "timeline_frames.parquet",
    "timeline_events.parquet",
)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def workspace_root(workspace_root_arg: str | Path | None = None) -> Path:
    if workspace_root_arg is not None:
        return Path(workspace_root_arg).expanduser().resolve()
    return Path(ML_LAB_ROOT).resolve()


def pinned_path(root: Path) -> Path:
    return Path(root) / "configs" / "pinned_eval_ids.json"


def data_dir(root: Path, data_dir_arg: str | Path | None = None) -> Path:
    if data_dir_arg is not None:
        return Path(data_dir_arg).expanduser().resolve()
    env = None
    import os

    env = os.environ.get("STAGE3_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return Path(root) / "data"


def stage3_artifacts_dir(root: Path) -> Path:
    return Path(root) / "artifacts" / "stage3"


def stage3_figures_dir(root: Path) -> Path:
    return Path(root) / "reports" / "figures" / STAGE3_FIGURE_SUBDIR


def manifest_path(root: Path) -> Path:
    return stage3_artifacts_dir(root) / "manifest.json"


def prediction_path(root: Path, model_name: str) -> Path:
    from src.common import slugify

    return stage3_artifacts_dir(root) / f"preds_{slugify(model_name)}.parquet"


# ---------------------------------------------------------------------------
# AFK-clean train and frozen splits
# ---------------------------------------------------------------------------


def afk_match_ids(frame: pd.DataFrame) -> set[str]:
    """Match ids where ANY player had ``had_afk_teammate == True``."""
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
    return set(frame.loc[flags.to_numpy(), "match_id"].astype(str).unique().tolist())


def load_pinned(root: Path, path: Path | None = None) -> dict[str, Any]:
    pinned = load_pinned_eval_ids(path or pinned_path(root))
    if pinned is None:
        raise FileNotFoundError(
            f"Frozen pinned eval file not found: {path or pinned_path(root)}. "
            "Stage 3 must reuse the Stage 2.6 Pinned Eval Set unchanged."
        )
    return pinned


def make_stage3_split(
    df: pd.DataFrame,
    root: Path,
    *,
    path: Path | None = None,
    exclude_afk_train: bool = True,
    max_train_matches: int | None = None,
) -> tuple[PinnedSplit, int, int, dict[str, Any]]:
    """Return PinnedSplit (AFK-clean train), seed, stability_min_matches, info."""
    pinned = load_pinned(root, path)
    split_seed = int(pinned.get("seed", 42))
    target_cfg = dict(pinned.get("targets") or {})
    stability_min_matches = int(
        target_cfg.get("stability_min_matches", DEFAULT_STABILITY_MIN_MATCHES)
    )
    split = make_pinned_splits(
        df,
        pinned_path=path or pinned_path(root),
        seed=split_seed,
        max_train_matches=max_train_matches,
        write_pinned=False,
    )
    info: dict[str, Any] = {
        "pinned_path": str((path or pinned_path(root))),
        "split_seed": split_seed,
        "stability_min_matches": stability_min_matches,
        "split_summary": split.summary(),
        "afk_train_filter": {},
    }
    train_idx = np.asarray(split.train_idx, dtype=int)
    afk = afk_match_ids(df)
    before_matches = set(df.iloc[train_idx]["match_id"].astype(str).unique().tolist())
    removed = sorted(before_matches & afk) if exclude_afk_train else []
    if removed and exclude_afk_train:
        keep = ~df.iloc[train_idx]["match_id"].astype(str).isin(set(removed)).to_numpy()
        train_idx = train_idx[keep]
    after_matches = set(df.iloc[train_idx]["match_id"].astype(str).unique().tolist())
    info["afk_train_filter"] = {
        "exclude_afk_train": bool(exclude_afk_train),
        "n_afk_matches_total": int(len(afk)),
        "n_train_matches_before": int(len(before_matches)),
        "n_train_matches_removed": int(len(removed)) if exclude_afk_train else 0,
        "n_train_matches_after": int(len(after_matches)),
        "n_train_rows_before": int(len(split.train_idx)),
        "n_train_rows_after": int(len(train_idx)),
    }
    # Replace train indices with AFK-clean ones while keeping every other pin.
    split.train_idx = train_idx
    return split, split_seed, stability_min_matches, info


def build_stage3_frame(
    df: pd.DataFrame,
    timeline_path: str | Path | None,
    split: PinnedSplit,
    *,
    exclude_afk_train: bool = True,
    timeline_frames: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the Stage 2.6 feature frame with train-only role Z-scores."""
    frame = build_stage2_feature_frame(df)
    frame = add_timeline_early_features(
        frame,
        timeline_path=timeline_path,
        timeline_frames=timeline_frames,
    )
    if "player_rank" not in frame.columns:
        frame["player_rank"] = resolve_player_rank(frame)
    if "tier_numeric" in frame.columns and pd.to_numeric(
        frame["tier_numeric"], errors="coerce"
    ).notna().any():
        skill_target = pd.to_numeric(frame["tier_numeric"], errors="coerce").astype(float)
    else:
        skill_target = resolve_player_rank(frame).astype(float)
    frame["_skill_target"] = skill_target
    train_idx = np.asarray(split.train_idx, dtype=int)
    train_mask = np.zeros(len(frame), dtype=bool)
    train_mask[train_idx] = True
    # Stage 3: dynamically include optional 15+ macro columns (only if present
    # in the snapshot) and fit their role Z-scores on train only.
    from src.features import available_stage3_macro_features

    macro_cols = list(available_stage3_macro_features(frame))
    role_z_base = list(STAGE26_ROLE_Z_BASE) + [c for c in macro_cols if c not in STAGE26_ROLE_Z_BASE]
    frame, _role_z_info = add_role_z_features(
        frame,
        base_columns=role_z_base,
        train_mask=train_mask,
        position_col="position",
    )
    frame.attrs["stage3_macro_features"] = macro_cols
    frame.attrs["stage3_role_z_base"] = role_z_base
    frame.attrs["role_z_info"] = _role_z_info
    frame.attrs.update(df.attrs)
    return frame


def make_stage3_stability_split(
    frame: pd.DataFrame,
    split: PinnedSplit,
    *,
    min_matches: int | None = None,
    min_players: int = 10,
) -> StabilityEvalSplit:
    if min_matches is None:
        # The pinned config carries the exact Stage 2.6 min_matches (25).
        min_matches = 25
    return make_pinned_stability_eval(
        frame,
        split,
        min_matches=int(min_matches),
        cohort_col="cohort",
        cohort_value="stability",
        player_col="player_id",
        match_col="match_id",
        time_col="game_start_timestamp",
    )


def sample_indices_by_matches(
    frame: pd.DataFrame,
    idx: np.ndarray,
    max_matches: int | None,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Optionally subsample rows to at most ``max_matches`` matches."""
    idx = np.asarray(idx, dtype=int)
    if max_matches is None or max_matches <= 0:
        return idx
    matches = frame.iloc[idx]["match_id"].astype(str).unique()
    if len(matches) <= max_matches:
        return idx
    rng = np.random.default_rng(int(seed))
    chosen = set(rng.choice(matches, size=int(max_matches), replace=False).tolist())
    mask = frame.iloc[idx]["match_id"].astype(str).isin(chosen).to_numpy()
    return idx[mask]


def make_smoke_subset(
    frame: pd.DataFrame,
    split: PinnedSplit,
    stability_split: StabilityEvalSplit,
    *,
    n_train_matches: int = 40,
    n_val_matches: int = 20,
    n_test_matches: int = 20,
    n_stability_matches: int = 80,
    seed: int = 42,
) -> tuple[pd.DataFrame, PinnedSplit, StabilityEvalSplit, dict[str, np.ndarray]]:
    """Build a tiny self-consistent frame/split for CLI ``--smoke`` runs."""
    from src.splits import make_stability_eval

    train_src = np.asarray(split.train_idx, dtype=int)
    val_src = np.asarray(split.val_idx, dtype=int)
    test_src = np.asarray(split.test_idx, dtype=int)
    stab_src = stability_split.rows["row_index"].to_numpy(dtype=int)
    parts = [
        sample_indices_by_matches(frame, train_src, n_train_matches, seed=seed),
        sample_indices_by_matches(frame, val_src, n_val_matches, seed=seed + 1),
        sample_indices_by_matches(frame, test_src, n_test_matches, seed=seed + 2),
        sample_indices_by_matches(frame, stab_src, n_stability_matches, seed=seed + 3),
    ]
    offsets: list[int] = []
    total = 0
    for part in parts:
        offsets.append(total)
        total += len(part)
    smoke = pd.concat([frame.iloc[p] for p in parts], ignore_index=True)
    smoke.attrs.update(frame.attrs)
    tr = np.arange(offsets[0], offsets[0] + len(parts[0]), dtype=int)
    va = np.arange(offsets[1], offsets[1] + len(parts[1]), dtype=int)
    te = np.arange(offsets[2], offsets[2] + len(parts[2]), dtype=int)
    st = np.arange(offsets[3], offsets[3] + len(parts[3]), dtype=int)
    smoke_split = PinnedSplit(
        train_idx=tr,
        val_idx=va,
        test_idx=te,
        stability_idx=st,
        meta={"method": "smoke", "seed": int(seed)},
    )
    smoke_stability = make_stability_eval(
        smoke,
        min_matches=1,
        cohort_col="cohort",
        cohort_value="stability",
        player_col="player_id",
        match_col="match_id",
        time_col="game_start_timestamp",
    )
    root = Path(ML_LAB_ROOT)
    indices = {"train": tr, "val": va, "test": te, "stability": st}
    return smoke, smoke_split, smoke_stability, indices


def assert_no_leaky_feature_names(columns: Iterable[str]) -> None:
    cols = list(columns)
    assert_no_leaky_columns(cols)
    assert_no_team_or_outcome_proxies(cols)


def stability_score_series(
    frame: pd.DataFrame, idx: np.ndarray, values: Sequence[float] | np.ndarray
) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype="float64", name="score")
    out.iloc[np.asarray(idx, dtype=int)] = np.asarray(values, dtype=float)
    return out


# ---------------------------------------------------------------------------
# Metrics / harness helpers
# ---------------------------------------------------------------------------


def note_with_data(note: str, frame: pd.DataFrame) -> str:
    label = data_source_label(frame)
    suffix = f" | data={label}"
    if frame.attrs.get("is_demo"):
        suffix += " — SYNTHETIC DEMO, not real results"
    return (note or "").strip() + suffix


def compute_val_metrics(
    model_name: str,
    frame: pd.DataFrame,
    val_idx: np.ndarray,
    scores: Sequence[float] | np.ndarray,
    *,
    win_prob: Sequence[float] | np.ndarray | None = None,
    rank_col: str = "player_rank",
    tier_col: str = "tier_label",
) -> dict[str, float | None]:
    """Lightweight metrics on val (no stability / no leaderboard writes)."""
    eval_df = frame.iloc[np.asarray(val_idx, dtype=int)].copy().reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = evaluate_predictions(
            model_name,
            eval_df,
            np.asarray(scores, dtype=float),
            win_prob=None if win_prob is None else np.asarray(win_prob, dtype=float),
            rank_col=rank_col,
            tier_col=tier_col,
            player_col="player_id",
            match_col="match_id",
            team_col="team_id",
            stability_min_matches=10_000,  # skip stability on val
        )
    keys = (
        "win_roc_auc",
        "win_logloss",
        "win_brier",
        "rank_spearman",
        "adjacent_tier_auc",
        "teammate_corr",
        "within_tier_teammate_corr",
    )
    return {k: result.metrics.get(k) for k in keys}


def run_player_harness(
    harness: ValidationHarness,
    *,
    model_name: str,
    model_type: str,
    frame: pd.DataFrame,
    split: PinnedSplit,
    stability_split: StabilityEvalSplit,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    stability_idx: np.ndarray,
    scores: Mapping[str, Sequence[float] | np.ndarray],
    win_prob: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    teacher_scores: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    note: str = "",
    config: Mapping[str, Any] | None = None,
    details: Mapping[str, Any] | None = None,
    artifacts: Mapping[str, Any] | None = None,
    model_obj: Any = None,
    feature_importance: pd.DataFrame | None = None,
    timeline: Any | None = None,
    extra_figures: Sequence[str | Path] | None = None,
    make_plots: bool = True,
    experiment_name: str = STAGE3_EXPERIMENT_NAME,
    dataset_tag: str = "snap_20k",
    stability_min_matches: int = 25,
    tracker: Any | None = None,
    stability_time_col: str = "game_start_timestamp",
) -> Any:
    """Log one player-level Stage 3 model through ValidationHarness."""
    test_idx = np.asarray(test_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    stability_idx = np.asarray(stability_idx, dtype=int)
    test_pred = frame.iloc[test_idx].copy()
    test_pred["score"] = np.asarray(scores["test"], dtype=float)
    if win_prob is not None and win_prob.get("test") is not None:
        test_pred["win_prob"] = np.asarray(win_prob["test"], dtype=float)
    if teacher_scores is not None and teacher_scores.get("test") is not None:
        test_pred["teacher_score"] = np.asarray(teacher_scores["test"], dtype=float)
    test_pred = test_pred.reset_index(drop=True)

    stab_series = stability_score_series(
        frame, stability_idx, np.asarray(scores["stability"], dtype=float)
    )
    artifacts = dict(artifacts or {})
    artifacts.setdefault("predictions_test.parquet", test_pred)
    artifacts.setdefault("split_summary.json", split.summary())
    if "val" in scores:
        val_pred = frame.iloc[val_idx][["match_id", "player_id"]].copy()
        val_pred["score"] = np.asarray(scores["val"], dtype=float)
        if win_prob is not None and win_prob.get("val") is not None:
            val_pred["win_prob"] = np.asarray(win_prob["val"], dtype=float)
        if teacher_scores is not None and teacher_scores.get("val") is not None:
            val_pred["teacher_score"] = np.asarray(teacher_scores["val"], dtype=float)
        artifacts.setdefault("predictions_val.parquet", val_pred.reset_index(drop=True))
    if feature_importance is not None:
        artifacts.setdefault("feature_importance.csv", feature_importance)

    train_match_ids = frame.iloc[np.asarray(train_idx, dtype=int)]["match_id"].astype(str).unique()
    split_counts = {
        "n_train_matches": int(len(train_match_ids)),
        "n_train_rows": int(len(train_idx)),
        "n_val_matches": int(frame.iloc[val_idx]["match_id"].nunique()),
        "n_test_matches": int(frame.iloc[test_idx]["match_id"].nunique()),
        "n_stability_players": int(len(stability_split.player_ids)),
    }
    run = harness.run(
        model_name=model_name,
        eval_df=test_pred,
        scores=test_pred["score"].to_numpy(dtype=float),
        win_prob=(
            test_pred["win_prob"].to_numpy(dtype=float)
            if "win_prob" in test_pred.columns
            else None
        ),
        teacher_scores=(
            test_pred["teacher_score"].to_numpy(dtype=float)
            if "teacher_score" in test_pred.columns
            else None
        ),
        model_type=model_type,
        experiment_name=experiment_name,
        note=note_with_data(note, frame),
        config=dict(config or {}),
        tracker=tracker,
        model=model_obj,
        artifacts=artifacts,
        extra_figures=list(extra_figures) if extra_figures else None,
        feature_importance=feature_importance,
        timeline=timeline,
        make_plots=make_plots,
        plot_title=model_name,
        split_seed=int(split.meta.get("seed", 42)) if split.meta else 42,
        data_source=data_source_label(frame),
        dataset_tag=dataset_tag,
        details=dict(details or {}),
        **split_counts,
        n_teammates=4,
        teammate_seed=42,
        rank_col="player_rank",
        tier_col="tier_label",
        stability_split=stability_split,
        stability_df=frame,
        stability_scores=stab_series,
        stability_min_matches=int(stability_min_matches),
        cohort_col="cohort",
        cohort_value="stability",
        stability_time_col=stability_time_col,
        train_match_ids=train_match_ids,
    )
    return run


# ---------------------------------------------------------------------------
# Predictions & manifest
# ---------------------------------------------------------------------------


def build_prediction_records(
    frame: pd.DataFrame,
    model_name: str,
    indices: Mapping[str, np.ndarray],
    scores: Mapping[str, Sequence[float] | np.ndarray],
    *,
    extra_columns: Mapping[str, Mapping[str, Sequence[float] | np.ndarray]] | None = None,
) -> pd.DataFrame:
    """Long table with val/test/stability rows for cross-script reuse."""
    extra_columns = dict(extra_columns or {})
    parts: list[pd.DataFrame] = []
    for split_name, idx in indices.items():
        idx = np.asarray(idx, dtype=int)
        part = frame.iloc[idx][["match_id", "player_id"]].copy().reset_index(drop=True)
        part["split"] = split_name
        part["model_name"] = model_name
        part["score"] = np.asarray(scores[split_name], dtype=float)
        for col, by_split in extra_columns.items():
            if split_name in by_split and by_split[split_name] is not None:
                part[col] = np.asarray(by_split[split_name], dtype=float)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    return out


def save_predictions(root: Path, model_name: str, records: pd.DataFrame) -> Path:
    path = prediction_path(root, model_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    records.to_parquet(path, index=False)
    return path


def load_predictions(root: Path, model_name: str) -> pd.DataFrame:
    path = prediction_path(root, model_name)
    if not path.exists():
        raise FileNotFoundError(f"Predictions for {model_name} not found: {path}")
    return pd.read_parquet(path)


def load_manifest(root: Path) -> dict[str, Any]:
    path = manifest_path(root)
    if not path.exists():
        return {"models": {}}
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"models": {}}
    data.setdefault("models", {})
    return data


def register_manifest(root: Path, model_name: str, entry: Mapping[str, Any]) -> dict[str, Any]:
    path = manifest_path(root)
    data = load_manifest(root)
    payload = dict(entry)
    payload.setdefault("model_name", model_name)
    payload.setdefault("timestamp", utc_now_iso())
    data["models"][model_name] = payload
    data["updated_at"] = utc_now_iso()
    write_json(path, data)
    return data


def merge_on_split(
    base_rows: pd.DataFrame,
    preds: pd.DataFrame,
    column: str = "score",
    *,
    fill_na: bool = True,
) -> np.ndarray:
    """Align a long prediction table onto ``base_rows`` (match_id, player_id, split)."""
    left = base_rows[["match_id", "player_id", "split"]].copy()
    left["_row"] = np.arange(len(left))
    keys = ["match_id", "player_id", "split"]
    right = preds[keys + [column]].copy()
    right = right.drop_duplicates(subset=keys, keep="last")
    merged = left.merge(right, on=keys, how="left", sort=False)
    merged = merged.sort_values("_row")
    values = pd.to_numeric(merged[column], errors="coerce").to_numpy(dtype=float)
    if np.isnan(values).all():
        raise ValueError(f"Prediction column '{column}' is empty after merge")
    # Fill rare missing rows with the median so downstream metrics stay finite.
    if fill_na and np.isnan(values).any():
        med = float(np.nanmedian(values))
        values = np.where(np.isnan(values), med, values)
    return values


def window_bounds(match_ids: Sequence[str], n: int, start: int, size: int) -> np.ndarray:
    """Deterministic slice helper used by smoke scripts."""
    arr = np.asarray(match_ids)
    return np.unique(np.clip(np.arange(start, start + n), 0, max(len(arr) - 1, 0)))[:size]
