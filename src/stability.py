"""Out-of-fold prediction helper for honest Split-Half stability evaluation.

Split-Half stability must never be computed on scores from matches that a model
saw during training.  :func:`compute_oof_predictions` produces out-of-fold
win-probability predictions for every row using match-grouped K-fold CV:
each fold fits a fresh preprocessing + model pipeline on whole matches from
the training folds only and scores the held-out matches.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .features import prepare_feature_frame
from .splits import make_group_kfold


def positive_class_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return P(class=1 | X) robustly, including single-class edge cases."""
    proba = pipe.predict_proba(X)
    proba = np.asarray(proba, dtype=float)
    if "model" in pipe.named_steps:
        classes = list(pipe.named_steps["model"].classes_)
    else:
        classes = list(pipe.classes_)
    if 1 in classes:
        target_index = classes.index(1)
    elif 0 in classes:
        # A fold with only negatives has P(win) == 0 for every row.
        return np.zeros(len(X), dtype=float)
    else:
        target_index = len(classes) - 1
    return np.asarray(proba[:, target_index], dtype=float)


def compute_oof_predictions(
    df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    categorical_features: Sequence[str] = (),
    pipeline_factory: Callable[[int], Pipeline],
    target_col: str = "win",
    group_col: str = "match_id",
    n_splits: int = 5,
    seed: int = 42,
    stratify: bool = True,
    rank_col: str | None = None,
) -> pd.Series:
    """Generate strict match-grouped out-of-fold P(win) for every row.

    Parameters
    ----------
    df:
        Full dataset (all rows, canonical schema).
    feature_cols / categorical_features:
        Feature columns and declared categorical feature names.
    pipeline_factory:
        Callable ``fold_idx -> unfitted sklearn Pipeline``.  It is called once
        per fold so preprocessing (imputer / scaler / one-hot encoder) and the
        estimator are fitted only on that fold's training matches.
    n_splits:
        Number of match-grouped folds (clamped to the number of matches).
    seed:
        Random seed for deterministic grouped fold assignment.

    Returns
    -------
    pandas.Series
        OOF win probabilities aligned to ``df.index``.  ``.attrs`` contains
        ``oof=True``, ``fold_ids`` (per-row validation fold id), ``n_splits``
        and ``group_col`` so tests can verify that every match stayed inside a
        single fold.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame")
    if group_col not in df.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame")
    if len(df) == 0:
        raise ValueError("Cannot compute out-of-fold predictions on an empty DataFrame")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")

    y_series = pd.to_numeric(df[target_col], errors="coerce")
    if y_series.isna().any():
        raise ValueError(f"Target column '{target_col}' contains missing values")
    y = y_series.astype(int).to_numpy()

    n_groups = int(df[group_col].nunique(dropna=True))
    effective_splits = int(min(int(n_splits), n_groups))
    if effective_splits < 2:
        raise ValueError(
            f"Need at least 2 match groups for out-of-fold predictions, got {n_groups}"
        )

    folds = make_group_kfold(
        df,
        n_splits=effective_splits,
        group_col=group_col,
        target_col=target_col,
        seed=int(seed),
        stratify=bool(stratify),
        rank_col=rank_col,
    )
    X = prepare_feature_frame(df, list(feature_cols), list(categorical_features))

    oof = np.full(len(df), np.nan, dtype=float)
    fold_ids = np.full(len(df), -1, dtype=int)
    for fold_idx, (train_idx, valid_idx) in enumerate(folds):
        if len(valid_idx) == 0:
            continue
        pipe = pipeline_factory(fold_idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X.iloc[train_idx], y[train_idx])
            probs = positive_class_proba(pipe, X.iloc[valid_idx])
        oof[valid_idx] = np.asarray(probs, dtype=float)
        fold_ids[valid_idx] = fold_idx

    if (fold_ids < 0).any():
        raise RuntimeError("Out-of-fold predictions do not cover every row")
    if not np.isfinite(oof).all():
        raise RuntimeError("Out-of-fold predictions contain NaN/inf values")

    result = pd.Series(oof, index=df.index, dtype="float64", name="oof_win_prob")
    result.attrs.update(
        {
            "oof": True,
            "fold_ids": fold_ids.copy(),
            "n_splits": int(effective_splits),
            "group_col": group_col,
            "target_col": target_col,
        }
    )
    return result
