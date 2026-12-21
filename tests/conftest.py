"""Pytest configuration: make the repository root importable and share small fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ML_LAB_ROOT = Path(__file__).resolve().parents[1]
if str(ML_LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_LAB_ROOT))

from src.data import generate_demo_dataset  # noqa: E402


@pytest.fixture(scope="session")
def demo_df() -> pd.DataFrame:
    """Small schema-realistic synthetic dataset for tests (~1500 rows)."""
    return generate_demo_dataset(
        n_matches=140,
        n_regular_players=160,
        n_stability_players=14,
        min_games_stability=26,
        max_games_stability=30,
        seed=123,
    )


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(2026)
