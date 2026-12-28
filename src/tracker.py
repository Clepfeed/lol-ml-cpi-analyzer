"""Lightweight local / Colab-compatible experiment tracker.

Every run is stored in ``experiments/{run_id}_{model_slug}/``:

* ``config.json``   -- resolved experiment config
* ``metrics.json``  -- metrics, details, metadata, figure/artifact links
* ``model.joblib``  -- fitted model (if supplied)
* ``artifacts/``    -- predictions, feature importance, etc.
* ``figures.json``  -- links to ``reports/figures/...`` plots
* ``report.md``     -- human-readable report with metrics and figures

A compact row is automatically appended/updated in
``docs/EXPERIMENTS_LOG.md`` between ``EXPERIMENTS_TABLE_START/END`` markers.
No external service (MLflow/W&B) is required, so it works locally and in
Google Colab / Drive.
"""

from __future__ import annotations

import os
import shutil
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from .common import (
    EXPERIMENTS_DIR,
    EXPERIMENTS_LOG_PATH,
    ML_LAB_ROOT,
    format_metric,
    slugify,
    utc_now_iso,
    write_json,
)
from .evaluator import (
    ALL_METRICS,
    METRIC_GROUPS,
    METRIC_LABELS,
)

TABLE_START = "<!-- EXPERIMENTS_TABLE_START -->"
TABLE_END = "<!-- EXPERIMENTS_TABLE_END -->"

LOG_COLUMNS: list[str] = [
    "Date (UTC)",
    "Run ID",
    "Model",
    "Experiment",
    "Note",
    "Dataset",
    "n_train_m",
    "n_train_rows",
    "n_val_m",
    "n_test_m",
    "n_stab_players",
    "ROC-AUC",
    "LogLoss",
    "Brier",
    "Rank ρ",
    "Adj-Tier AUC",
    "Split-Half r",
    "Split-Half ρ",
    "Teammate corr",
    "Teacher R²",
    "Teacher ρ",
    "Report",
]
LOG_HEADER_LINE = "| " + " | ".join(LOG_COLUMNS) + " |"
LOG_SEPARATOR_LINE = "|" + "|".join(["---"] * len(LOG_COLUMNS)) + "|"

DEFAULT_LOG_TEMPLATE = f"""# Experiments Log

> Файл обновляется автоматически при каждом запуске через `src/tracker.py`
> (`ExperimentTracker.log_run`). Не редактируйте строки таблицы вручную между
> маркерами — запускайте эксперимент, и строка появится сама.
>
> Запуск базового пайплайна: `python run_baseline.py`
> (локально или в Colab из репозитория `lol-ml-cpi-analyzer`).

{TABLE_START}
{LOG_HEADER_LINE}
{LOG_SEPARATOR_LINE}
{TABLE_END}
"""


@dataclass
class ExperimentRunResult:
    run_id: str
    model_name: str
    experiment_name: str
    run_dir: Path
    report_path: Path
    report_rel: str
    timestamp: str
    figures: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    metrics_path: Path | None = None
    config_path: Path | None = None
    model_path: Path | None = None


def _new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def _escape_cell(value: Any) -> str:
    text = str(value if value is not None else "")
    text = text.replace("\r", " ").replace("\n", " ").replace("|", "\\|")
    return text.strip()


def _sanitize_metric_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return None if (np.isnan(number) or np.isinf(number)) else number
    return value


# ---------------------------------------------------------------------------
# EXPERIMENTS_LOG.md maintenance
# ---------------------------------------------------------------------------


def _ensure_log_file(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(DEFAULT_LOG_TEMPLATE, encoding="utf-8")
        return DEFAULT_LOG_TEMPLATE
    text = path.read_text(encoding="utf-8")
    if TABLE_START not in text or TABLE_END not in text:
        prefix = text.rstrip()
        if prefix:
            prefix += "\n\n"
        text = (
            prefix
            + f"{TABLE_START}\n{LOG_HEADER_LINE}\n{LOG_SEPARATOR_LINE}\n{TABLE_END}\n"
        )
        path.write_text(text, encoding="utf-8")
    return text


def _upsert_log_row(path: Path, run_id: str, row_line: str) -> None:
    text = _ensure_log_file(path)
    before, rest = text.split(TABLE_START, 1)
    body, after = rest.split(TABLE_END, 1)
    data_lines: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) >= 2 and cells[0] == "Date (UTC)":
            continue
        if all(set(c) <= {"-", ":", " "} for c in cells if c):
            continue
        data_lines.append(stripped)
    replaced = False
    new_lines: list[str] = []
    for line in data_lines:
        cells = line.strip("|").split("|")
        existing_run_id = cells[1].strip() if len(cells) > 1 else ""
        if existing_run_id == run_id:
            new_lines.append(row_line)
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.append(row_line)
    table = "\n".join([LOG_HEADER_LINE, LOG_SEPARATOR_LINE, *new_lines])
    new_text = f"{before}{TABLE_START}\n{table}\n{TABLE_END}{after}"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, path)


def _format_count(value: Any) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _escape_cell(value) or "—"
    if not np.isfinite(number):
        return "—"
    return str(int(round(number)))


def _format_log_row(
    *,
    timestamp: str,
    run_id: str,
    model_name: str,
    experiment_name: str,
    note: str,
    metrics: Mapping[str, Any],
    report_link: str,
    dataset_tag: str | None = None,
    n_train_matches: int | None = None,
    n_train_rows: int | None = None,
    n_val_matches: int | None = None,
    n_test_matches: int | None = None,
    n_stability_players: int | None = None,
) -> str:
    display_date = (
        timestamp[:16].replace("T", " ")
        if "T" in timestamp[:11]
        else timestamp
    )
    cells = [
        display_date,
        run_id,
        _escape_cell(model_name),
        _escape_cell(experiment_name),
        _escape_cell(note),
        _escape_cell(dataset_tag or "—"),
        _format_count(n_train_matches),
        _format_count(n_train_rows),
        _format_count(n_val_matches),
        _format_count(n_test_matches),
        _format_count(n_stability_players),
        format_metric(metrics.get("win_roc_auc")),
        format_metric(metrics.get("win_logloss")),
        format_metric(metrics.get("win_brier")),
        format_metric(metrics.get("rank_spearman")),
        format_metric(metrics.get("adjacent_tier_auc")),
        format_metric(metrics.get("split_half_r")),
        format_metric(metrics.get("split_half_spearman")),
        format_metric(metrics.get("teammate_corr")),
        format_metric(metrics.get("teacher_fidelity_r2")),
        format_metric(metrics.get("teacher_fidelity_spearman")),
        f"[report]({report_link})",
    ]
    return "| " + " | ".join(cells) + " |"


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------


class ExperimentTracker:
    """Local / Colab-compatible experiment tracker."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        *,
        experiments_dir: str | Path | None = None,
        docs_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(workspace_root).resolve() if workspace_root else ML_LAB_ROOT
        self.experiments_dir = (
            Path(experiments_dir).resolve()
            if experiments_dir is not None
            else (self.root / "experiments" if workspace_root is not None else EXPERIMENTS_DIR)
        )
        self.docs_dir = (
            Path(docs_dir).resolve()
            if docs_dir is not None
            else (self.root / "docs" if workspace_root is not None else EXPERIMENTS_LOG_PATH.parent)
        )
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.docs_dir / "EXPERIMENTS_LOG.md"

    # -- public API --------------------------------------------------------
    def log_run(
        self,
        model_name: str,
        metrics: Mapping[str, Any] | None = None,
        *,
        experiment_name: str | None = None,
        note: str = "",
        config: Mapping[str, Any] | None = None,
        figures: Mapping[str, Any] | Sequence[Any] | None = None,
        model: Any = None,
        artifacts: Mapping[str, Any] | None = None,
        model_type: str | None = None,
        run_id: str | None = None,
        data_source: str | None = None,
        dataset_tag: str | None = None,
        n_train_matches: int | None = None,
        n_train_rows: int | None = None,
        n_val_matches: int | None = None,
        n_test_matches: int | None = None,
        n_stability_players: int | None = None,
        details: Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
        timestamp: str | None = None,
    ) -> ExperimentRunResult:
        timestamp = timestamp or utc_now_iso()
        run_id = str(run_id) if run_id else _new_run_id()
        if extra:
            extra_map = dict(extra)
            if dataset_tag is None:
                dataset_tag = extra_map.get("dataset_tag")
            if n_train_matches is None:
                n_train_matches = extra_map.get("n_train_matches")
            if n_train_rows is None:
                n_train_rows = extra_map.get("n_train_rows")
            if n_val_matches is None:
                n_val_matches = extra_map.get("n_val_matches")
            if n_test_matches is None:
                n_test_matches = extra_map.get("n_test_matches")
            if n_stability_players is None:
                n_stability_players = extra_map.get("n_stability_players")
        experiment_name = str(experiment_name or "")
        model_slug = slugify(model_name)
        base_name = f"{run_id}_{model_slug}"
        run_dir = self.experiments_dir / base_name
        if run_dir.exists():
            run_dir = self.experiments_dir / f"{base_name}_{uuid.uuid4().hex[:4]}"
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # --- config & model ------------------------------------------------
        config_path = write_json(run_dir / "config.json", dict(config or {}))
        model_path: Path | None = None
        model_rel = ""
        if model is not None:
            model_path = run_dir / "model.joblib"
            joblib.dump(model, model_path)
            model_rel = model_path.name

        # --- artifacts -----------------------------------------------------
        artifact_map: dict[str, str] = {}
        for raw_name, value in (artifacts or {}).items():
            saved = self._save_artifact(artifacts_dir, str(raw_name), value)
            if saved is not None:
                artifact_map[str(raw_name)] = saved

        # --- figures -------------------------------------------------------
        figure_map: dict[str, str] = {}
        if figures:
            items = figures.items() if isinstance(figures, Mapping) else [
                (Path(str(f)).stem, f) for f in figures
            ]
            for raw_key, value in items:
                path = Path(value)
                if not path.is_absolute():
                    if (self.root / path).exists():
                        path = self.root / path
                    else:
                        path = Path.cwd() / path
                if not path.exists():
                    warnings.warn(f"Figure file does not exist and was skipped: {path}")
                    continue
                try:
                    rel = os.path.relpath(path.resolve(), run_dir.resolve()).replace(os.sep, "/")
                except ValueError:  # different drive on Windows -> keep absolute POSIX path
                    rel = path.resolve().as_posix()
                key = str(raw_key) or path.stem
                if key in figure_map:
                    key = f"{key}_{len(figure_map)}"
                figure_map[key] = rel
        write_json(run_dir / "figures.json", figure_map)

        # --- metrics.json --------------------------------------------------
        safe_metrics = {
            str(k): _sanitize_metric_value(v) for k, v in dict(metrics or {}).items()
        }
        payload = {
            "run_id": run_id,
            "model_name": model_name,
            "model_type": model_type or "",
            "experiment_name": experiment_name,
            "timestamp": timestamp,
            "data_source": data_source or "",
            "dataset_tag": dataset_tag or "",
            "n_train_matches": n_train_matches,
            "n_train_rows": n_train_rows,
            "n_val_matches": n_val_matches,
            "n_test_matches": n_test_matches,
            "n_stability_players": n_stability_players,
            "note": note,
            "metrics": safe_metrics,
            "details": dict(details or {}),
            "config_path": "config.json",
            "model_path": model_rel,
            "figures": figure_map,
            "artifacts": artifact_map,
        }
        if extra:
            payload["extra"] = dict(extra)
        metrics_path = write_json(run_dir / "metrics.json", payload)

        # --- report.md -----------------------------------------------------
        report_path = run_dir / "report.md"
        report_rel_from_root = os.path.relpath(report_path, self.root).replace(os.sep, "/")
        report_md = self._render_report(
            run_id=run_id,
            model_name=model_name,
            model_type=model_type or "",
            experiment_name=experiment_name,
            timestamp=timestamp,
            data_source=data_source or "",
            note=note,
            metrics=safe_metrics,
            details=dict(details or {}),
            config=dict(config or {}),
            figure_map=figure_map,
            artifact_map=artifact_map,
            model_rel=model_rel,
            dataset_tag=dataset_tag,
            n_train_matches=n_train_matches,
            n_train_rows=n_train_rows,
            n_val_matches=n_val_matches,
            n_test_matches=n_test_matches,
            n_stability_players=n_stability_players,
        )
        report_path.write_text(report_md, encoding="utf-8")

        # --- docs/EXPERIMENTS_LOG.md --------------------------------------
        report_link_from_docs = os.path.relpath(
            report_path.resolve(), self.docs_dir.resolve()
        ).replace(os.sep, "/")
        row_line = _format_log_row(
            timestamp=timestamp,
            run_id=run_id,
            model_name=model_name,
            experiment_name=experiment_name,
            note=note,
            metrics=safe_metrics,
            report_link=report_link_from_docs,
            dataset_tag=dataset_tag,
            n_train_matches=n_train_matches,
            n_train_rows=n_train_rows,
            n_val_matches=n_val_matches,
            n_test_matches=n_test_matches,
            n_stability_players=n_stability_players,
        )
        _upsert_log_row(self.log_path, run_id, row_line)

        return ExperimentRunResult(
            run_id=run_id,
            model_name=model_name,
            experiment_name=experiment_name,
            run_dir=run_dir,
            report_path=report_path,
            report_rel=report_rel_from_root,
            timestamp=timestamp,
            figures=figure_map,
            artifacts=artifact_map,
            metrics_path=metrics_path,
            config_path=config_path,
            model_path=model_path,
        )

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _save_artifact(artifacts_dir: Path, raw_name: str, value: Any) -> str | None:
        name = Path(raw_name).name or "artifact"
        if isinstance(value, (str, Path)):
            source = Path(value)
            if not source.is_absolute():
                if (ML_LAB_ROOT / source).exists():
                    source = ML_LAB_ROOT / source
                elif (Path.cwd() / source).exists():
                    source = Path.cwd() / source
            if source.exists() and source.is_file():
                target = artifacts_dir / (name if Path(name).suffix else source.name)
                shutil.copy2(source, target)
                return f"artifacts/{target.name}"
            # plain string value -> store as text
            target = artifacts_dir / (name if Path(name).suffix else f"{name}.txt")
            target.write_text(str(value), encoding="utf-8")
            return f"artifacts/{target.name}"
        if isinstance(value, pd.DataFrame):
            if name.lower().endswith(".parquet"):
                target = artifacts_dir / name
                value.to_parquet(target, index=False)
            else:
                target = artifacts_dir / (name if name.lower().endswith(".csv") else f"{name}.csv")
                value.to_csv(target, index=False)
            return f"artifacts/{target.name}"
        if isinstance(value, (Mapping, list, tuple)):
            lowered = name.lower()
            if lowered.endswith((".joblib", ".pkl", ".pickle")):
                target = artifacts_dir / name
                joblib.dump(value, target)
                return f"artifacts/{target.name}"
            target = artifacts_dir / (name if lowered.endswith(".json") else f"{name}.json")
            write_json(target, value)
            return f"artifacts/{target.name}"
        if isinstance(value, bytes):
            target = artifacts_dir / name
            target.write_bytes(value)
            return f"artifacts/{target.name}"
        target = artifacts_dir / (name if Path(name).suffix else f"{name}.joblib")
        joblib.dump(value, target)
        return f"artifacts/{target.name}"

    @staticmethod
    def _render_report(
        *,
        run_id: str,
        model_name: str,
        model_type: str,
        experiment_name: str,
        timestamp: str,
        data_source: str,
        note: str,
        metrics: Mapping[str, Any],
        details: Mapping[str, Any],
        config: Mapping[str, Any],
        figure_map: Mapping[str, str],
        artifact_map: Mapping[str, str],
        model_rel: str,
        dataset_tag: str | None = None,
        n_train_matches: int | None = None,
        n_train_rows: int | None = None,
        n_val_matches: int | None = None,
        n_test_matches: int | None = None,
        n_stability_players: int | None = None,
    ) -> str:
        lines: list[str] = []
        lines.append(f"# Отчёт об эксперименте: {model_name}")
        lines.append("")
        if "SYNTHETIC" in str(data_source).upper():
            lines.append(
                "> ⚠️ **Данные синтетические (demo).** Положите реальный "
                "`player_match.parquet` в `data/` и перезапустите пайплайн, "
                "чтобы получить настоящие метрики."
            )
            lines.append("")
        lines.append("## Метаданные")
        lines.append("")
        lines.append("| Поле | Значение |")
        lines.append("|---|---|")
        meta_rows = [
            ("Run ID", run_id),
            ("Модель", model_name),
            ("Тип модели", model_type or "—"),
            ("Эксперимент", experiment_name or "—"),
            ("Дата (UTC)", timestamp),
            ("Источник данных", data_source or "—"),
            ("Dataset tag", dataset_tag or "—"),
            ("n_train_matches", _format_count(n_train_matches)),
            ("n_train_rows", _format_count(n_train_rows)),
            ("n_val_matches", _format_count(n_val_matches)),
            ("n_test_matches", _format_count(n_test_matches)),
            ("n_stability_players", _format_count(n_stability_players)),
            ("Заметка", note or "—"),
        ]
        for key, value in meta_rows:
            lines.append(f"| {key} | {_escape_cell(value)} |")
        lines.append("")

        lines.append("## Метрики Validation Harness")
        lines.append("")
        lines.append("| Группа | Метрика | Код | Значение |")
        lines.append("|---|---|---|---|")
        group_titles = {
            "win": "1. Win / калибровка (test)",
            "rank": "2. Rank Discrimination (test)",
            "stability": "3. Split-Half Stability",
            "stability_diagnostics": "3b. Within-player / on-role diagnostics (stability)",
            "independence": "4. Teammate Independence",
            "fidelity": "5. Teacher Fidelity (Student)",
        }
        for group, keys in METRIC_GROUPS.items():
            for i, key in enumerate(keys):
                group_label = group_titles.get(group, group) if i == 0 else ""
                lines.append(
                    f"| {group_label} | {METRIC_LABELS.get(key, key)} | `{key}` | "
                    f"{format_metric(metrics.get(key))} |"
                )
        lines.append("")

        if figure_map:
            lines.append("## Графики")
            lines.append("")
            for key, rel in figure_map.items():
                lines.append(f"### {key}")
                lines.append("")
                lines.append(f"![{key}]({rel})")
                lines.append("")
                lines.append(f"Файл: [{Path(rel).name}]({rel})")
                lines.append("")
        else:
            lines.append("## Графики")
            lines.append("")
            lines.append("_Графики для этого запуска не сгенерированы._")
            lines.append("")

        lines.append("## Артефакты")
        lines.append("")
        if model_rel:
            lines.append(f"- Модель (веса): [{model_rel}]({model_rel})")
        if artifact_map:
            for name, rel in artifact_map.items():
                lines.append(f"- `{name}`: [{rel}]({rel})")
        lines.append("- Конфиг: [config.json](config.json)")
        lines.append("- Метрики: [metrics.json](metrics.json)")
        if figure_map:
            lines.append("- Ссылки на графики: [figures.json](figures.json)")
        lines.append("")

        if details:
            lines.append("## Детали оценки")
            lines.append("")
            lines.append("```json")
            import json

            from .common import dumps_json

            details_text = dumps_json(dict(details), indent=2)
            lines.append(details_text if len(details_text) < 6000 else details_text[:6000] + "\n...")
            lines.append("```")
            lines.append("")

        lines.append("## Конфигурация запуска")
        lines.append("")
        lines.append("```json")
        from .common import dumps_json

        config_text = dumps_json(dict(config), indent=2)
        lines.append(config_text if len(config_text) < 8000 else config_text[:8000] + "\n...")
        lines.append("```")
        lines.append("")
        return "\n".join(lines)
