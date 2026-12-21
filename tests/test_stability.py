"""Tests for strict match-grouped out-of-fold stability predictions."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor, split_feature_types
from src.stability import compute_oof_predictions


def test_oof_predictions_cover_all_rows_and_keep_matches_in_one_fold(demo_df):
    feature_cols = [
        "kills",
        "deaths",
        "assists",
        "gold_diff_at_15",
        "cs_diff_at_15",
        "position",
        "champion",
    ]
    categorical = ["position", "champion"]
    numeric, cat = split_feature_types(demo_df, feature_cols, categorical)
    calls: list[int] = []

    def factory(fold_idx: int) -> Pipeline:
        calls.append(fold_idx)
        prep = build_preprocessor(
            numeric, cat, scale_numeric=True, one_hot_min_frequency=5
        )
        return Pipeline(
            [
                ("preprocess", prep),
                ("model", LogisticRegression(max_iter=300, C=0.5)),
            ]
        )

    oof = compute_oof_predictions(
        demo_df,
        feature_cols=feature_cols,
        categorical_features=categorical,
        pipeline_factory=factory,
        target_col="win",
        group_col="match_id",
        n_splits=5,
        seed=42,
        stratify=True,
        rank_col="player_rank",
    )
    assert len(calls) == 5
    assert len(oof) == len(demo_df)
    assert oof.index.equals(demo_df.index)
    assert np.isfinite(oof.to_numpy()).all()
    assert ((oof >= 0.0) & (oof <= 1.0)).all()
    assert oof.attrs["oof"] is True
    assert oof.attrs["n_splits"] == 5
    assert oof.attrs["group_col"] == "match_id"

    fold_ids = np.asarray(oof.attrs["fold_ids"])
    assert len(fold_ids) == len(demo_df)
    assert set(np.unique(fold_ids)) == set(range(5))
    # Every match must stay entirely inside a single validation fold.
    per_match_folds = (
        demo_df.assign(_fold=fold_ids).groupby("match_id")["_fold"].nunique()
    )
    assert (per_match_folds == 1).all()


def test_oof_predictions_rejects_invalid_inputs(demo_df):
    with pytest.raises(ValueError, match="n_splits"):
        compute_oof_predictions(
            demo_df,
            feature_cols=["kills"],
            pipeline_factory=lambda _: Pipeline([]),
            n_splits=1,
        )
    with pytest.raises(KeyError):
        compute_oof_predictions(
            demo_df.drop(columns=["win"]),
            feature_cols=["kills"],
            pipeline_factory=lambda _: Pipeline([]),
            target_col="win",
            n_splits=2,
        )
