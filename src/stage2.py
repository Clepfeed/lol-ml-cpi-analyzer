"""Stage 2C dual-head (Impact + Execution Skill) combination helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.3, 0.5, 0.7)
DEFAULT_SCORE_CENTER: float = 56.0
DEFAULT_SCORE_SCALE: float = 12.0


def fit_standardizer(values: Any) -> tuple[float, float]:
    array = np.asarray(values, dtype=float).ravel()
    array = array[np.isfinite(array)]
    if len(array) == 0:
        return 0.0, 1.0
    mean = float(np.mean(array))
    std = float(np.std(array))
    if not np.isfinite(std) or std <= 1e-12:
        std = 1.0
    return mean, std


def apply_standardizer(values: Any, stats: tuple[float, float]) -> np.ndarray:
    array = np.asarray(values, dtype=float).ravel()
    mean, std = stats
    return (array - mean) / (std if abs(std) > 1e-12 else 1.0)


def combine_dual_head(
    impact: Any,
    skill: Any,
    *,
    alpha: float,
    impact_stats: tuple[float, float],
    skill_stats: tuple[float, float],
    center: float = DEFAULT_SCORE_CENTER,
    scale: float = DEFAULT_SCORE_SCALE,
    clip: tuple[float, float] = (0.0, 100.0),
) -> np.ndarray:
    """Standardize both heads and map their mix onto the CPI-like 0..100 scale.

    ``alpha`` is the weight of the Impact Head; ``1 - alpha`` weights the
    Execution Skill Head.  The linear map is centered at ~56 like CPI.
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    impact_z = apply_standardizer(impact, impact_stats)
    skill_z = apply_standardizer(skill, skill_stats)
    combined_z = alpha * impact_z + (1.0 - alpha) * skill_z
    score = center + scale * combined_z
    if clip is not None:
        score = np.clip(score, clip[0], clip[1])
    return np.asarray(score, dtype=float)


def fit_win_calibrator(scores: Any, y_true: Any) -> Pipeline:
    """Fit Platt-style win calibration on train scores only."""
    x = np.asarray(scores, dtype=float).ravel().reshape(-1, 1)
    y = (np.asarray(y_true, dtype=float).ravel() > 0.5).astype(int)
    calibrator = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"),
            ),
        ]
    )
    calibrator.fit(x, y)
    return calibrator


def predict_win_prob(calibrator: Pipeline, scores: Any) -> np.ndarray:
    x = np.asarray(scores, dtype=float).ravel().reshape(-1, 1)
    proba = calibrator.predict_proba(x)
    classes = list(getattr(calibrator.steps[-1][1], "classes_", [0, 1]))
    if 1 in classes:
        return np.asarray(proba[:, classes.index(1)], dtype=float)
    return np.zeros(len(x), dtype=float)


def quick_auc(y_true: Any, y_score: Any) -> float:
    y = (np.asarray(y_true, dtype=float).ravel() > 0.5).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(y_score, dtype=float).ravel()))
