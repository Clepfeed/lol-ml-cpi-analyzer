#!/usr/bin/env python
"""Import Stage 3 Colab results (``stage3_colab_results.zip``) locally.

Usage::

    python import_colab_results.py --zip stage3_colab_results.zip

What it does (safely, without touching the frozen pinned split file):

1. Validates every zip member against zip-slip (absolute paths / ``..``) and
   ignores unrelated paths outside the Stage 3 allow-list.
2. Extracts new ``experiments/*`` runs, ``reports/figures/03_stage3_neural/*``,
   ``artifacts/*`` (Student weights / EBM curves), ``reports/leaderboard_stage3.csv``,
   ``reports/stage3_summary.json`` and ``docs/STAGE3_FULL_REPORT.md``.
3. Merges rows from ``reports/leaderboard_stage3.csv`` into the local
   ``reports/leaderboard.csv`` via ``update_leaderboard`` (upsert by
   model_name + experiment_name; every existing row is preserved).
4. Upserts the imported runs into ``docs/EXPERIMENTS_LOG.md``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common import utc_now_iso
from src.evaluator import LEADERBOARD_COLUMNS, update_leaderboard
from src.tracker import _format_log_row, _upsert_log_row

ALLOWED_EXACT_FILES: set[str] = {
    "reports/leaderboard_stage3.csv",
    "reports/stage3_summary.json",
    "docs/STAGE3_FULL_REPORT.md",
}
ALLOWED_PREFIXES: tuple[str, ...] = (
    "experiments/",
    "reports/figures/03_stage3_neural/",
    "artifacts/",
)
ALLOWED_REPORT_PREFIX = "reports/stage3_"


def _normalize_member_name(name: str) -> str | None:
    raw = str(name).replace("\\", "/")
    if not raw or raw.endswith("/"):
        return None
    if raw.startswith("/") or raw.startswith("~"):
        return None
    parts = PurePosixPath(raw).parts
    if any(part in ("..", "") for part in parts):
        return None
    if ":" in parts[0]:
        return None
    norm = "/".join(parts)
    return norm


def _is_allowed(norm: str) -> bool:
    if norm in ALLOWED_EXACT_FILES:
        return True
    if any(norm.startswith(prefix) for prefix in ALLOWED_PREFIXES):
        return True
    if norm.startswith(ALLOWED_REPORT_PREFIX) and norm.endswith(".json") and "/" not in norm[len("reports/") :]:
        return True
    return False


def safe_extract_stage3(zip_path: str | Path, dest_dir: str | Path) -> dict[str, Any]:
    """Extract allow-listed members only; return info about skipped/unsafe files."""
    zip_path = Path(zip_path)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    skipped: list[str] = []
    unsafe: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename
            norm = _normalize_member_name(raw_name)
            if norm is None:
                unsafe.append(raw_name)
                continue
            if not _is_allowed(norm):
                skipped.append(norm)
                continue
            target = (dest / norm).resolve()
            try:
                target.relative_to(dest.resolve())
            except ValueError:
                unsafe.append(raw_name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            extracted.append(norm)
    return {"extracted": extracted, "skipped": skipped, "unsafe": unsafe}


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _merge_leaderboard(extracted_stage3_lb: Path, root: Path) -> tuple[int, list[str]]:
    stage3_lb = pd.read_csv(extracted_stage3_lb)
    if "model_name" not in stage3_lb.columns:
        return 0, []
    local_lb_path = root / "reports" / "leaderboard.csv"
    imported_names: list[str] = []
    count = 0
    for _, row in stage3_lb.iterrows():
        raw = row.to_dict()
        row_dict: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in LEADERBOARD_COLUMNS and key not in {
                "player_rank_spearman",
            }:
                # Keep only known leaderboard columns; extra stage3 summary data
                # belongs in reports/stage3_summary.json.
                continue
            if isinstance(value, float) and np.isnan(value):
                value = np.nan
            row_dict[key] = value
        if not str(row_dict.get("model_name") or "").strip():
            continue
        update_leaderboard(row_dict, local_lb_path, replace_by_model=True)
        imported_names.append(str(row_dict["model_name"]))
        count += 1
    return count, imported_names


def _update_experiment_log(stage3_lb_path: Path, root: Path) -> int:
    lb = pd.read_csv(stage3_lb_path)
    if lb.empty or "model_name" not in lb.columns:
        return 0
    log_path = root / "docs" / "EXPERIMENTS_LOG.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        # Let tracker create its canonical template on first upsert.
        pass
    rows_written = 0
    for _, row in lb.iterrows():
        run_id = str(row.get("run_id") or "").strip()
        model_name = str(row.get("model_name") or "").strip()
        if not run_id or not model_name:
            continue
        report_path = str(row.get("report_path") or "").strip()
        if report_path:
            report_link = report_path if report_path.startswith("../") else f"../{report_path}"
        else:
            report_link = f"../experiments/{run_id}_{model_name}/report.md"
        metrics = row.to_dict()
        row_line = _format_log_row(
            timestamp=str(row.get("timestamp") or utc_now_iso()),
            run_id=run_id,
            model_name=model_name,
            experiment_name=str(row.get("experiment_name") or ""),
            note=str(row.get("note") or ""),
            metrics=metrics,
            report_link=report_link,
            dataset_tag=None if pd.isna(row.get("dataset_tag")) else str(row.get("dataset_tag")),
            n_train_matches=None if pd.isna(row.get("n_train_matches")) else row.get("n_train_matches"),
            n_train_rows=None if pd.isna(row.get("n_train_rows")) else row.get("n_train_rows"),
            n_val_matches=None if pd.isna(row.get("n_val_matches")) else row.get("n_val_matches"),
            n_test_matches=None if pd.isna(row.get("n_test_matches")) else row.get("n_test_matches"),
            n_stability_players=None if pd.isna(row.get("n_stability_players")) else row.get("n_stability_players"),
        )
        _upsert_log_row(log_path, run_id, row_line)
        rows_written += 1
    return rows_written


def import_colab_results(
    zip_path: str | Path,
    *,
    root: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Import a Stage 3 Colab results zip into the local repository."""
    root_path = Path(root).expanduser().resolve() if root is not None else ROOT
    zip_path = Path(zip_path).expanduser().resolve()
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip archive not found: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Not a valid zip archive: {zip_path}")

    summary: dict[str, Any] = {
        "zip_path": str(zip_path),
        "root": str(root_path),
        "dry_run": bool(dry_run),
    }
    with tempfile.TemporaryDirectory(prefix="stage3_import_") as tmp:
        tmp_dir = Path(tmp)
        extract_info = safe_extract_stage3(zip_path, tmp_dir)
        extracted = extract_info["extracted"]
        summary["n_files_extracted"] = len(extracted)
        summary["skipped_files"] = extract_info["skipped"][:20]
        summary["unsafe_files"] = extract_info["unsafe"]
        summary["n_skipped"] = len(extract_info["skipped"])
        copied_files: list[str] = []
        copied_experiments: list[str] = []

        if dry_run:
            summary.update(
                {
                    "copied_files": extracted,
                    "leaderboard_rows_merged": 0,
                    "experiment_log_rows": 0,
                    "imported_models": [],
                }
            )
            return summary

        for rel in extracted:
            src = tmp_dir / rel
            parts = PurePosixPath(rel).parts
            if parts[0] == "experiments":
                dst = root_path / rel
                _copy_file(src, dst)
                exp_dir = parts[1] if len(parts) > 2 else rel
                if exp_dir not in copied_experiments:
                    copied_experiments.append(exp_dir)
                copied_files.append(rel)
            elif rel.startswith("reports/figures/03_stage3_neural/"):
                _copy_file(src, root_path / rel)
                copied_files.append(rel)
            elif parts[0] == "artifacts":
                _copy_file(src, root_path / rel)
                copied_files.append(rel)
            elif rel in ("reports/leaderboard_stage3.csv", "reports/stage3_summary.json", "docs/STAGE3_FULL_REPORT.md"):
                _copy_file(src, root_path / rel)
                copied_files.append(rel)
            elif rel.startswith("reports/stage3_") and rel.endswith(".json"):
                _copy_file(src, root_path / rel)
                copied_files.append(rel)

        lb_imported = tmp_dir / "reports" / "leaderboard_stage3.csv"
        merged_rows = 0
        imported_models: list[str] = []
        log_rows = 0
        if lb_imported.exists():
            merged_rows, imported_models = _merge_leaderboard(lb_imported, root_path)
            log_rows = _update_experiment_log(lb_imported, root_path)

        summary.update(
            {
                "copied_files": copied_files,
                "copied_experiments": copied_experiments,
                "leaderboard_rows_merged": merged_rows,
                "imported_models": imported_models,
                "experiment_log_rows": log_rows,
                "leaderboard_path": str(root_path / "reports" / "leaderboard.csv"),
                "report_path": str(root_path / "docs" / "STAGE3_FULL_REPORT.md"),
            }
        )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Import Stage 3 Colab results zip into local repo")
    p.add_argument("--zip", required=True, help="Path to stage3_colab_results.zip")
    p.add_argument("--root", default=None, help="Repository root (default: directory of this script)")
    p.add_argument("--dry-run", action="store_true", help="Only inspect the archive, do not write files")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = import_colab_results(args.zip, root=args.root, dry_run=args.dry_run)
    print("Imported Stage 3 Colab results:")
    print(f"  files extracted : {summary['n_files_extracted']}")
    print(f"  files copied    : {len(summary.get('copied_files', []))}")
    print(f"  experiments     : {summary.get('copied_experiments', [])}")
    print(f"  leaderboard rows: {summary.get('leaderboard_rows_merged', 0)} -> {summary.get('leaderboard_path', '')}")
    print(f"  models          : {summary.get('imported_models', [])}")
    print(f"  experiment log  : {summary.get('experiment_log_rows', 0)} rows upserted")
    if summary.get("unsafe_files"):
        print(f"  skipped unsafe  : {summary['unsafe_files']}")
    if summary.get("n_skipped"):
        print(f"  skipped unrelated files: {summary['n_skipped']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
