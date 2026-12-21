"""YAML experiment config helpers."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .common import ML_LAB_ROOT


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML (or JSON) experiment config and return a plain dict."""
    path = Path(path)
    if not path.is_absolute():
        path = ML_LAB_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        import json

        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Config must be a mapping: {path}")
    return copy.deepcopy(dict(data))


def deep_update(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge *overrides* into a copy of *base*."""
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in overrides.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def set_seed(seed: int) -> None:
    """Seed Python / NumPy (and optionally torch if installed)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # optional
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():  # pragma: no cover
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
