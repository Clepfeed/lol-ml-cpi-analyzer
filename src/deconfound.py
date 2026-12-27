"""Stage 2 residual-xG deconfounding, OOF helpers and Double ML audit.

The functions here implement three clean, self-contained building blocks:

1. :class:`OOFResidualizer` -- match-grouped OOF (train) / fold-average
   (val/test) regression of key player stats on team context confounders
   ``[position, allies_gd15, allies_kills_15, duration_seconds]``.  Residuals
   ``Y - E[Y | team context]`` measure how much a player outperformed what
   their teammates' state predicts.
2. :func:`oof_group_regression` -- strict match-grouped GroupKFold OOF
   predictions for a regressor (used by the Execution Skill Head so Split-Half
   stability never sees its own match during fitting).
3. :func:`double_ml_robinson` -- manual 5-fold cross-fitted Robinson
   partialling-out estimator (Double ML) built on LightGBM regressors for the
   causal audit of controllable discipline factors.

All group splits are made strictly by ``match_id``.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from .features import add_clean_individual_features, prepare_feature_frame

POSITION_CATEGORIES: tuple[str, ...] = ("TOP", "JUNGLE", "MID", "BOTTOM", "SUPPORT")

DEFAULT_RESIDUAL_TARGETS: tuple[str, ...] = (
    "dpm",
    "dgr",
    "cspm",
    "kill_participation_pct",
    "deaths_per_30m",
    "gold_diff_at_15",
    "plates_diff",
)

DEFAULT_DECONFOUNDER_NUMERIC: tuple[str, ...] = (
    "allies_gd15",
    "allies_kills_15",
    "duration_seconds",
    "my_lane_support_balance_15_pct",
)

DML_CONFOUNDER_COLUMNS: tuple[str, ...] = (
    "position",
    "allies_gd15",
    "allies_kills_15",
    "gold_diff_at_15",
    "duration_seconds",
)

CAUSAL_FACTORS: tuple[dict[str, Any], ...] = (
    {
        "factor": "deaths_before_obj_per_30m",
        "treatment_col": "deaths_before_obj_per_30m",
        "treatment_scale": 1.0,
        "unit": "per +1 death before objective / 30m",
        "subset": None,
    },
    {
        "factor": "isolated_deaths_per_30m",
        "treatment_col": "isolated_deaths_per_30m",
        "treatment_scale": 1.0,
        "unit": "per +1 isolated death / 30m",
        "subset": None,
    },
    {
        "factor": "gold_unspent_at_death_avg",
        "treatment_col": "gold_unspent_at_death_avg",
        "treatment_scale": 1000.0,
        "unit": "per +1000g unspent at death",
        "subset": None,
    },
    {
        "factor": "team_bounties_presence_pct",
        "treatment_col": "team_bounties_presence_pct",
        "treatment_scale": 10.0,
        "unit": "per +10pp presence in team bounties",
        "subset": "has_team_bounties == True",
    },
    {
        "factor": "hoarding_1400g_minutes_pct",
        "treatment_col": "hoarding_1400g_minutes_pct",
        "treatment_scale": 10.0,
        "unit": "per +10pp minutes holding >=1400g",
        "subset": None,
    },
    {
        "factor": "my_lane_support_balance_15_pct",
        "treatment_col": "my_lane_support_balance_15_pct",
        "treatment_scale": 10.0,
        "unit": "per +10pp my-lane support balance (ally - enemy)",
        "subset": None,
    },
)


def build_stage2_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return canonical frame + clean individual features + deconfounder context.

    ``allies_gd15`` and ``allies_kills_15`` are team-derived context columns
    used *only* as confounders inside :class:`OOFResidualizer` and Double ML.
    They are never added to a model's clean feature list.
    """
    frame = add_clean_individual_features(df)

    def _num(name: str) -> pd.Series:
        if name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce").astype("float64")
        return pd.Series(np.nan, index=frame.index, dtype="float64")

    frame["allies_gd15"] = _num("team_gold_diff_at_15") - _num("gold_diff_at_15")
    frame["allies_kills_15"] = _num("team_kills_at_15") - _num("kills_at_15")
    return frame


def _light_regressor(seed: int = 42, *, n_estimators: int = 160) -> Any:
    """Small LightGBM regressor with HistGradientBoosting fallback."""
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=int(n_estimators),
            learning_rate=0.05,
            num_leaves=15,
            max_depth=-1,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.05,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=int(seed),
            verbose=-1,
        )
    except ImportError:  # pragma: no cover - fallback when LightGBM absent
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=int(n_estimators),
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=int(seed),
        )


def _build_confounder_matrix(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    position_col: str = "position",
) -> pd.DataFrame:
    if position_col in df.columns:
        pos = (
            df[position_col]
            .astype("string")
            .str.strip()
            .str.upper()
            .fillna("__missing__")
        )
    else:
        pos = pd.Series("__missing__", index=df.index, dtype="string")
    data: dict[str, np.ndarray] = {}
    for category in POSITION_CATEGORIES:
        data[f"pos_{category}"] = (pos == category).astype(float).to_numpy()
    for column in numeric_cols:
        if column in df.columns:
            data[column] = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        else:
            data[column] = np.full(len(df), np.nan, dtype=float)
    return pd.DataFrame(data, index=df.index)


def _group_folds(groups: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    n_unique = int(pd.Series(groups).nunique(dropna=False))
    effective = int(min(max(2, int(n_splits)), n_unique))
    if n_unique < 2:
        raise ValueError(
            f"Need at least 2 match groups for grouped cross-fitting, got {n_unique}"
        )
    splitter = GroupKFold(n_splits=effective)
    return [(np.asarray(tr, dtype=int), np.asarray(va, dtype=int)) for tr, va in splitter.split(groups, groups=groups)]


class OOFResidualizer:
    """Match-grouped OOF residualiser for Stage 2B/2C deconfounding.

    ``fit_transform(train_df)`` fits one lightweight regressor per target and
    fold on ``train_df`` only (GroupKFold by ``match_id``) and returns OOF
    residuals ``Y - Yhat_oof``.  ``transform(other_df)`` uses the average of
    the fitted fold models to predict expected values on val/test/other rows.
    Because every fold model excludes its validation matches, a match's own
    outcome never influences its residual.
    """

    def __init__(
        self,
        target_columns: Sequence[str] = DEFAULT_RESIDUAL_TARGETS,
        confounder_numeric: Sequence[str] = DEFAULT_DECONFOUNDER_NUMERIC,
        *,
        position_col: str = "position",
        n_splits: int = 5,
        seed: int = 42,
        estimator_factory: Callable[[int], Any] | None = None,
        residual_prefix: str = "resid_",
    ) -> None:
        self.target_columns = tuple(str(c) for c in target_columns)
        self.confounder_numeric = tuple(str(c) for c in confounder_numeric)
        self.position_col = str(position_col)
        self.n_splits = int(n_splits)
        self.seed = int(seed)
        self.estimator_factory = estimator_factory
        self.residual_prefix = str(residual_prefix)
        self.fold_models_: dict[str, list[Any | None]] = {}
        self.n_splits_: int | None = None

    def _make_estimator(self, seed: int) -> Any:
        if self.estimator_factory is not None:
            return self.estimator_factory(seed)
        return _light_regressor(seed)

    def residual_name(self, target: str) -> str:
        return f"{self.residual_prefix}{target}"

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        *,
        group_col: str = "match_id",
    ) -> pd.DataFrame:
        if len(train_df) == 0:
            raise ValueError("Cannot fit residualizer on an empty DataFrame")
        if group_col not in train_df.columns:
            raise KeyError(f"Group column '{group_col}' not found in DataFrame")
        groups = train_df[group_col].astype(str).to_numpy()
        folds = _group_folds(groups, self.n_splits)
        self.n_splits_ = len(folds)
        X_conf = _build_confounder_matrix(
            train_df, self.confounder_numeric, position_col=self.position_col
        )
        residuals = pd.DataFrame(index=train_df.index)
        fold_ids = np.full(len(train_df), -1, dtype=int)
        for target in self.target_columns:
            if target in train_df.columns:
                y = pd.to_numeric(train_df[target], errors="coerce").to_numpy(dtype=float)
            else:
                y = np.full(len(train_df), np.nan, dtype=float)
            predicted = np.full(len(train_df), np.nan, dtype=float)
            models: list[Any | None] = []
            for fold_idx, (tr_idx, va_idx) in enumerate(folds):
                fold_ids[va_idx] = fold_idx
                tr_valid = tr_idx[np.isfinite(y[tr_idx])]
                if len(tr_valid) < 2 or len(va_idx) == 0:
                    fallback = (
                        float(np.nanmean(y[tr_valid])) if len(tr_valid) else 0.0
                    )
                    predicted[va_idx] = fallback
                    models.append(None)
                    continue
                estimator = self._make_estimator(self.seed + fold_idx)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    estimator.fit(X_conf.iloc[tr_valid], y[tr_valid])
                predicted[va_idx] = np.asarray(
                    estimator.predict(X_conf.iloc[va_idx]), dtype=float
                )
                models.append(estimator)
            self.fold_models_[target] = models
            residuals[self.residual_name(target)] = y - predicted
        residuals.attrs.update(
            {
                "oof": True,
                "fold_ids": fold_ids,
                "n_splits": int(len(folds)),
                "group_col": group_col,
                "target_columns": self.target_columns,
            }
        )
        return residuals

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fold_models_:
            raise RuntimeError("OOFResidualizer must be fitted with fit_transform first")
        X_conf = _build_confounder_matrix(
            df, self.confounder_numeric, position_col=self.position_col
        )
        residuals = pd.DataFrame(index=df.index)
        for target in self.target_columns:
            if target in df.columns:
                y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
            else:
                y = np.full(len(df), np.nan, dtype=float)
            available = [m for m in self.fold_models_.get(target, []) if m is not None]
            if available:
                predictions = np.vstack(
                    [np.asarray(m.predict(X_conf), dtype=float) for m in available]
                )
                expected = np.nanmean(predictions, axis=0)
            else:
                expected = np.zeros(len(df), dtype=float)
            residuals[self.residual_name(target)] = y - expected
        return residuals


def oof_group_regression(
    frame: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    target_col: str,
    model_factory: Callable[[int], Any],
    categorical_features: Sequence[str] = (),
    group_col: str = "match_id",
    n_splits: int = 5,
) -> pd.Series:
    """Strict match-grouped GroupKFold OOF regression predictions for all rows."""
    if target_col not in frame.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame")
    if group_col not in frame.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame")
    if len(frame) == 0:
        raise ValueError("Cannot compute OOF regression on an empty DataFrame")
    groups = frame[group_col].astype(str).to_numpy()
    folds = _group_folds(groups, n_splits)
    X = prepare_feature_frame(frame, list(feature_cols), list(categorical_features))
    y = pd.to_numeric(frame[target_col], errors="coerce").to_numpy(dtype=float)
    oof = np.full(len(frame), np.nan, dtype=float)
    fold_ids = np.full(len(frame), -1, dtype=int)
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        if len(va_idx) == 0:
            continue
        tr_valid = tr_idx[np.isfinite(y[tr_idx])]
        if len(tr_valid) < 2:
            oof[va_idx] = float(np.nanmean(y[np.isfinite(y)])) if np.isfinite(y).any() else 0.0
            fold_ids[va_idx] = fold_idx
            continue
        estimator = model_factory(fold_idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            estimator.fit(X.iloc[tr_valid], y[tr_valid])
            oof[va_idx] = np.asarray(estimator.predict(X.iloc[va_idx]), dtype=float)
        fold_ids[va_idx] = fold_idx
    if (fold_ids < 0).any():
        raise RuntimeError("OOF regression predictions do not cover every row")
    if not np.isfinite(oof).all():
        raise RuntimeError("OOF regression predictions contain NaN/inf")
    result = pd.Series(oof, index=frame.index, dtype="float64", name=f"oof_{target_col}")
    result.attrs.update(
        {
            "oof": True,
            "fold_ids": fold_ids,
            "n_splits": int(len(folds)),
            "group_col": group_col,
            "target_col": target_col,
        }
    )
    return result


def _dml_design_matrix(
    df: pd.DataFrame,
    confounder_cols: Sequence[str],
) -> pd.DataFrame:
    numeric_cols = [c for c in confounder_cols if c != "position"]
    X = _build_confounder_matrix(df, numeric_cols, position_col="position")
    # Ensure requested numeric columns are present in the requested order.
    if "position" not in confounder_cols:
        X = X[[c for c in X.columns if not c.startswith("pos_")]]
    return X


def double_ml_robinson(
    frame: pd.DataFrame,
    *,
    treatment_col: str,
    outcome_col: str = "win",
    confounder_cols: Sequence[str] = DML_CONFOUNDER_COLUMNS,
    treatment_scale: float = 1.0,
    group_col: str = "match_id",
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Manual 5-fold cross-fitted Double ML (Robinson partialling-out).

    Stage 1 fits LightGBM regressors ``E[Y|W]`` and ``E[T|W]`` on 4 folds and
    predicts residuals on the held-out fold.  Stage 2 estimates the partially
    linear effect with the Frisch-Waugh-Lovell formula on cross-fitted
    residuals and a heteroskedasticity-robust influence-function standard
    error.  ``treatment_scale`` divides the raw treatment so the returned
    coefficient is per one scaled unit (e.g. per +1000g or per +10pp).
    """
    if treatment_col not in frame.columns:
        raise KeyError(f"Treatment column '{treatment_col}' not found in DataFrame")
    if outcome_col not in frame.columns:
        raise KeyError(f"Outcome column '{outcome_col}' not found in DataFrame")
    if group_col not in frame.columns:
        raise KeyError(f"Group column '{group_col}' not found in DataFrame")

    scale = float(treatment_scale)
    if scale == 0.0:
        raise ValueError("treatment_scale must be non-zero")

    work = frame.copy()
    y_raw = pd.to_numeric(work[outcome_col], errors="coerce").to_numpy(dtype=float)
    t_raw = pd.to_numeric(work[treatment_col], errors="coerce").to_numpy(dtype=float)
    t_scaled = t_raw / scale
    valid = (
        np.isfinite(y_raw)
        & np.isfinite(t_scaled)
        & work[group_col].notna().to_numpy()
    )
    work = work.loc[valid].reset_index(drop=True)
    y = y_raw[valid]
    t = t_scaled[valid]
    n = len(work)
    if n < 10:
        return {
            "n_rows": int(n),
            "n_matches": int(work[group_col].nunique()) if n else 0,
            "theta": float("nan"),
            "se": float("nan"),
            "ate_pp": float("nan"),
            "se_pp": float("nan"),
            "ci_low_pp": float("nan"),
            "ci_high_pp": float("nan"),
            "treatment_mean": float(np.nanmean(t)) if n else float("nan"),
            "treatment_std": float(np.nanstd(t)) if n else float("nan"),
            "outcome_mean": float(np.nanmean(y)) if n else float("nan"),
            "t_resid_std": float("nan"),
            "y_resid_std": float("nan"),
        }

    groups = work[group_col].astype(str).to_numpy()
    folds = _group_folds(groups, n_splits)
    X_w = _dml_design_matrix(work, confounder_cols)
    y_res = np.full(n, np.nan, dtype=float)
    t_res = np.full(n, np.nan, dtype=float)

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        if len(tr_idx) < 2 or len(va_idx) == 0:
            continue
        model_y = _light_regressor(seed + 2 * fold_idx + 1, n_estimators=150)
        model_t = _light_regressor(seed + 2 * fold_idx + 2, n_estimators=150)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model_y.fit(X_w.iloc[tr_idx], y[tr_idx])
            model_t.fit(X_w.iloc[tr_idx], t[tr_idx])
            y_res[va_idx] = y[va_idx] - np.asarray(
                model_y.predict(X_w.iloc[va_idx]), dtype=float
            )
            t_res[va_idx] = t[va_idx] - np.asarray(
                model_t.predict(X_w.iloc[va_idx]), dtype=float
            )
    if not (np.isfinite(y_res).all() and np.isfinite(t_res).all()):
        raise RuntimeError("Double ML cross-fitting residuals contain NaN/inf")

    denom = float(np.sum(t_res**2))
    if denom <= 1e-12:
        theta = float("nan")
        se = float("nan")
    else:
        theta = float(np.sum(t_res * y_res) / denom)
        resid = y_res - theta * t_res
        # Influence-function (robust) SE for the partially linear model.
        score = t_res * resid
        se = float(np.sqrt(np.sum(score**2)) / denom)
    ci_low = theta - 1.96 * se if np.isfinite(se) else float("nan")
    ci_high = theta + 1.96 * se if np.isfinite(se) else float("nan")

    return {
        "n_rows": int(n),
        "n_matches": int(pd.Series(groups).nunique()),
        "n_folds": int(len(folds)),
        "outcome_mean": float(np.mean(y)),
        "treatment_mean": float(np.mean(t)),
        "treatment_std": float(np.std(t)),
        "t_resid_std": float(np.std(t_res)),
        "y_resid_std": float(np.std(y_res)),
        "theta": theta,
        "se": se,
        "ate_pp": float(theta * 100.0) if np.isfinite(theta) else float("nan"),
        "se_pp": float(se * 100.0) if np.isfinite(se) else float("nan"),
        "ci_low_pp": float(ci_low * 100.0) if np.isfinite(ci_low) else float("nan"),
        "ci_high_pp": float(ci_high * 100.0) if np.isfinite(ci_high) else float("nan"),
    }


def run_causal_audit(
    train_frame: pd.DataFrame,
    *,
    confounder_cols: Sequence[str] = DML_CONFOUNDER_COLUMNS,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Run the four factor Double ML audit and return a tidy DataFrame."""
    rows: list[dict[str, Any]] = []
    for spec in CAUSAL_FACTORS:
        subset = spec.get("subset")
        work = train_frame
        if subset == "has_team_bounties == True":
            if "_team_bounties_present" in work.columns:
                mask = (
                    pd.to_numeric(
                        work["_team_bounties_present"], errors="coerce"
                    ).fillna(0)
                    == 1
                )
                work = work.loc[mask]
            elif "has_team_bounties" in work.columns:
                mask = (
                    pd.to_numeric(work["has_team_bounties"], errors="coerce").fillna(0)
                    == 1
                )
                work = work.loc[mask]
            elif "team_bounties_presence_pct" in work.columns:
                work = work.loc[
                    pd.to_numeric(
                        work["team_bounties_presence_pct"], errors="coerce"
                    ).notna()
                ]
        result = double_ml_robinson(
            work,
            treatment_col=str(spec["treatment_col"]),
            outcome_col="win",
            confounder_cols=confounder_cols,
            treatment_scale=float(spec["treatment_scale"]),
            n_splits=int(n_splits),
            seed=int(seed),
        )
        row = {
            "factor": spec["factor"],
            "treatment_col": spec["treatment_col"],
            "unit": spec["unit"],
            "subset": subset or "all_train",
            "treatment_scale": float(spec["treatment_scale"]),
            **result,
        }
        rows.append(row)
    return pd.DataFrame(rows)
