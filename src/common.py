"""Shared paths, small helpers and constants for the ML lab."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _default_root() -> Path:
    env = os.environ.get("ML_LAB_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


ML_LAB_ROOT: Path = _default_root()
CONFIGS_DIR: Path = ML_LAB_ROOT / "configs"
DATA_DIR: Path = ML_LAB_ROOT / "data"
REPORTS_DIR: Path = ML_LAB_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
LEADERBOARD_PATH: Path = REPORTS_DIR / "leaderboard.csv"
EXPERIMENTS_DIR: Path = ML_LAB_ROOT / "experiments"
DOCS_DIR: Path = ML_LAB_ROOT / "docs"
EXPERIMENTS_LOG_PATH: Path = DOCS_DIR / "EXPERIMENTS_LOG.md"
NOTEBOOKS_DIR: Path = ML_LAB_ROOT / "notebooks"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def slugify(value: str, max_len: int = 64) -> str:
    """Filesystem-friendly slug for model/experiment names."""
    text = str(value).strip()
    text = re.sub(r"[^\w.\-]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("._-")
    if not text:
        text = "unnamed"
    return text[:max_len].rstrip("._-") or "unnamed"


def json_default(obj: Any) -> Any:
    """Best-effort JSON serializer for configs/metrics/artifacts."""
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return None if np.isnan(value) else value
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "to_dict"):
        try:
            return obj.to_dict()
        except Exception:  # pragma: no cover - defensive
            pass
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:  # pragma: no cover - defensive
            pass
    return str(obj)


def dumps_json(obj: Any, indent: int = 2) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=indent, default=json_default)


def write_json(path: Path, obj: Any, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dumps_json(obj, indent=indent) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_metric(value: Any, digits: int = 4) -> str:
    """Human-friendly metric formatting (em dash for missing values)."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(number):
        return "—"
    return f"{number:.{digits}f}"
