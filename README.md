# LoL Player Rating ML Lab (`Datataker_dashboard/ml_lab`)

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

Чистая, воспроизводимая среда для ML-экспериментов по оценке индивидуального
мастерства игроков League of Legends **без Ground Truth**: единый сплит по
матчам, анти-лизинговые признаки, Validation Harness на 5 групп метрик,
автоматические графики, локальный/Colab-трекер и единый лидерборд.

> **Данные из коробки:** если в `data/player_match.parquet` нет реального
> датасета, лаборатория автоматически генерирует синтетический
> `data/demo_player_match.parquet` и явно помечает все результаты как
> `SYNTHETIC DEMO`. Положите реальный `player_match.parquet` в `data/` (или
> передайте `--data path`) — он имеет приоритет, и перезапустите пайплайн.

---

## Быстрый старт

```bash
cd Datataker_dashboard/ml_lab
pip install -r requirements.txt

# Всё одной командой: Benchmark #0 (CPI) + LogReg + LightGBM + графики + логи
python run_baseline.py

# Только Benchmark #0 (эвристический CPI)
python run_baseline.py --heuristic-only

# На реальных данных
python run_baseline.py --data /path/to/player_match.parquet

# Тесты
python -m pytest tests -q
```

После запуска:

- `reports/leaderboard.csv` — единая таблица моделей;
- `reports/figures/00_cpi_benchmark/` и `reports/figures/01_baseline_logreg_lgbm/` — графики;
- `experiments/{run_id}_{model}/` — конфиг, `metrics.json`, `model.joblib`, артефакты, `figures.json`, `report.md`;
- `docs/EXPERIMENTS_LOG.md` — автообновляемый журнал запусков.

---

## Структура

```text
Datataker_dashboard/ml_lab/
├── configs/
│   ├── 00_cpi_benchmark.yaml      # split + калибровка Benchmark #0
│   ├── 01_baseline_logreg.yaml    # признаки + split + гиперпараметры LogReg
│   ├── 01_baseline_lgbm.yaml      # признаки + split + гиперпараметры LightGBM
│   └── README.md
├── src/
│   ├── cpi_heuristic.py           # Benchmark #0: копия CPI v2.0 из dashboard/app.py
│   ├── data.py                    # поиск/загрузка parquet, adapt_schema, demo-генератор
│   ├── splits.py                  # GroupShuffleSplit / StratifiedGroupKFold по match_id + stability_eval
│   ├── features.py                # anti-leakage список, препроцессинг, importance helpers
│   ├── evaluator.py               # Validation Harness: 5 групп метрик + leaderboard.csv
│   ├── plotting.py                # все графики (matplotlib, Agg)
│   ├── tracker.py                 # experiments/{run_id}_{model}/ + docs/EXPERIMENTS_LOG.md
│   ├── config.py / common.py      # YAML-конфиги, пути, утилиты
├── run_baseline.py                # one-command пайплайн: CPI → LogReg/LightGBM → отчёты
├── 01_baseline_logreg_lgbm.py     # чистый скрипт-эксперимент 01
├── data/                          # player_match.parquet (реальный) / demo_player_match.parquet
├── reports/
│   ├── leaderboard.csv
│   └── figures/{experiment_name}/…
├── experiments/{run_id}_{model_name}/…
├── docs/
│   ├── EXPERIMENT_PLAN.md         # Stage 1 → Stage 4 с чекбоксами
│   ├── EXPERIMENTS_LOG.md         # автообновляемая таблица запусков
│   ├── ANTI_LEAKAGE_RULES.md      # group split и запрещённые признаки
│   └── DATA_SCHEMA.md             # схема player_match.parquet и demo-данных
├── notebooks/
│   ├── 00_colab_setup_and_eda.ipynb
│   └── README.md
└── tests/                         # pytest: splits, evaluator, features, tracker, plots, CPI parity
```

---

## Validation Harness: 5 групп метрик

Для **любой** модели (эвристика CPI, LogReg, LightGBM, нейросеть, Student,
VAEP/timeline) достаточно передать `score` (ранжирующий скор) и, при наличии,
`win_prob` (вероятность победы) и `teacher_scores` (для Student):

| Группа | Колонки в `leaderboard.csv` | Смысл |
|---|---|---|
| 1. Win / калибровка (test) | `win_roc_auc`, `win_logloss`, `win_brier` | Насколько `win_prob` предсказывает победу и откалибрована. Для CPI вероятность получается Platt-калибровкой, обученной только на train. |
| 2. Rank Discrimination (test) | `rank_spearman`, `adjacent_tier_auc` | Spearman среднего скора игрока с рангом `Iron=1 … Challenger=10`; средний попарный ROC-AUC для соседних тиров (Iron vs Bronze, …, Grandmaster vs Challenger). |
| 3. Split-Half Stability | `split_half_r`, `split_half_spearman` | Когорта `stability` (игроки с `>=25` матчами), игры делятся хронологически на чётные/нечётные; корреляция средних скора половин между игроками. |
| 4. Teammate Independence | `teammate_corr` | Корреляция твоего скора со средним скором 4 случайных тиммейтов (сам игрок исключён). Чем ближе к 0, тем честнее модель. |
| 5. Teacher Fidelity (Student) | `teacher_fidelity_r2`, `teacher_fidelity_spearman` | Насколько Student воспроизводит `teacher_score`; для не-Student моделей — пусто (`NaN`/`—`). |

Дополнительные колонки лидерборда: `timestamp`, `run_id`, `experiment_name`,
`model_name`, `model_type`, `data_source`, `split_seed`, `n_test`, `note`,
`report_path`, `experiment_dir`.

### Строгий сплит (`src/splits.py`)

- `make_group_splits(df, test_size=0.2, val_size=0.25, seed=42)`:
  - `test` — `GroupShuffleSplit` по уникальным `match_id` (20% матчей);
  - `train/val` — `StratifiedGroupKFold` по `match_id` на оставшихся 80%
    (`val_size=0.25` → 4 фолда → 60/20/20);
  - все 10 строк матча всегда в одном сплите;
  - `assert_group_disjoint(split, df)` проверяет отсутствие пересечений
    `match_id` и полное покрытие строк.
- `make_group_kfold(...)` — StratifiedGroupKFold по `match_id` с проверкой
  отсутствия утечки в каждом фолде.
- `make_stability_eval(df, min_matches=25, cohort_value="stability")` —
  выбирает игроков когорты `stability` с `>=25` матчами, сортирует игры
  хронологически и назначает `even`/`odd` (1-я, 3-я, … / 2-я, 4-я, …).

### Анти-лизинг (`src/features.py`)

`LEAKY_COLUMNS` + паттерны запрещают: `win` и производные исхода, `lp_*`,
`cpi*`/`teacher_*`, идентификаторы/время/сплиты, `player_rank`/`tier`,
кросс-матчевые агрегаты (`player_avg_*`, `games_played`, `win_rate`),
`*_at_31` и т.п. `select_feature_columns` фильтрует их автоматически, а
`assert_no_leaky_columns` бросает `LeakageError`. Подробности и чек-лист:
[`docs/ANTI_LEAKAGE_RULES.md`](docs/ANTI_LEAKAGE_RULES.md).

---

## Benchmark #0 и эксперимент 01

- **Benchmark #0** (`benchmark_0_cpi_heuristic`): эвристический CPI v2.0
  скопирован из `dashboard/app.py` в `src/cpi_heuristic.py` (parity проверяется
  тестом `tests/test_cpi_heuristic.py`). Скор CPI (0..100) идёт в `rank_*`,
  `split_half_*`, `teammate_corr`; для `win_*` используется Platt-калибровка
  `LogisticRegression` на train-фолде.
- **Эксперимент 01** (`01_baseline_logreg_lgbm.py`): `LogisticRegression`
  (`C=0.5`, `class_weight=balanced`, scaling) и `LightGBM` (600 деревьев,
  `lr=0.03`, `num_leaves=31`) на одних и тех же не-leaky признаках и одном
  сплите; сохраняются `predictions_test.parquet`, `feature_importance.csv`,
  `model.joblib`, `report.md`, топ-20 признаков и все графики.

В демо-данных намеренно видно, почему важны все 5 групп метрик: LogReg/LightGBM
легко предсказывают победу по статистике матча, но имеют высокий
`teammate_corr` и низкий `split_half_r`, тогда как CPI стабилен и
ранг-дискриминирующ, но слабее по win-метрикам.

---

## Графики (`reports/figures/{experiment_name}/`)

Для каждого запуска через `ValidationHarness.run(..., make_plots=True)`:

- `{model}_score_distribution.png` — Violin + Boxplot скоров по тирам `Iron → Challenger`;
- `{model}_calibration.png` — Reliability Diagram (равночисленные бины, 95% CI, гистограмма вероятностей, ECE/Brier/LogLoss);
- `{model}_split_half.png` — Scatter средних скоров чётных vs нечётных игр с `r` и `ρ`;
- `{model}_top20_features.png` — топ-20 признаков (SHAP / EBM / gain LightGBM / `|coef|` LogReg; функция `plot_top_features` принимает готовый DataFrame важности);
- `timeline_template.png` — шаблон «Eval Bar вероятности победы по минутам матча» с аннотацией событий (для VAEP/timeline-моделей; `plot_win_probability_timeline`);
- `leaderboard_comparison.png` — мульти-панельный бар-чарт всех моделей из `leaderboard.csv`.

---

## Как добавить свою модель / Student-дистрилляцию

```python
from pathlib import Path
from src.common import ML_LAB_ROOT
from src.evaluator import ValidationHarness, load_leaderboard
from src.plotting import plot_leaderboard_comparison
from src.tracker import ExperimentTracker

tracker = ExperimentTracker(workspace_root=ML_LAB_ROOT)
harness = ValidationHarness(workspace_root=ML_LAB_ROOT, seed=42, tracker=tracker)

# eval_df — test-строки с исходным индексом df (нужны win, player_rank/tier,
# team_id, match_id, player_id и при наличии cohort/game_start_timestamp).
run = harness.run(
    model_name="student_cpi_distill",
    eval_df=test_df,
    scores=student_score,             # ranking score (например, 0..100)
    win_prob=student_win_prob,        # P(win) 0..1 (опционально)
    teacher_scores=teacher_score,     # для teacher_fidelity_* (опционально)
    model_type="student",
    experiment_name="03_student_distill",
    note="Distilled from CPI teacher",
    config=cfg,
    tracker=tracker,
    model=fitted_model,               # сохраняется в experiments/.../model.joblib
    artifacts={"predictions_test.parquet": test_pred_df},
    stability_split=stability_split,  # из make_stability_eval(full_df, min_matches=25)
    feature_importance=fi_top_df,     # DataFrame[feature, importance] для графика
    timeline={"timeline": timeline_df, "events": events},  # для VAEP/timeline
    make_plots=True,
)
print(run.result.metrics)
plot_leaderboard_comparison(load_leaderboard(), ML_LAB_ROOT / "reports/figures/03_student_distill/leaderboard_comparison.png")
```

Минимальный вызов без графиков/трекера: `harness.evaluate(model_name, eval_df, scores, win_prob=..., update_table=True)`.

---

## Трекер (`src/tracker.py`)

`ExperimentTracker.log_run(...)` создаёт `experiments/{run_id}_{model_slug}/`:

- `config.json` — итоговый конфиг;
- `metrics.json` — метрики, `details`, ссылки на графики/артефакты, `model_path`;
- `model.joblib` — веса/пайплайн (если переданы);
- `artifacts/` — `predictions_test.parquet`, `feature_importance.csv`, `calibration.json`, `split_summary.json` и др.;
- `figures.json` — относительные ссылки на `reports/figures/...`;
- `report.md` — читаемый отчёт с таблицей метрик и встроенными графиками.

Строка запуска автоматически добавляется/обновляется в
`docs/EXPERIMENTS_LOG.md` (дата, `run_id`, модель, заметка, ключевые метрики,
ссылка на `report.md`). Внешние сервисы не нужны — работает локально и в
Google Colab/Drive.

---

## Colab

1. Положите папку `Datataker_dashboard/ml_lab` в Google Drive (`MyDrive/Datataker_dashboard/ml_lab`)
   и реальный `player_match.parquet` в `ml_lab/data/`.
2. Откройте `notebooks/00_colab_setup_and_eda.ipynb` в Colab.
3. Ноутбук сам смонтирует Drive, найдёт `ml_lab`, установит зависимости,
   загрузит parquet через `polars`/`duckdb` (fallback pandas), проведёт EDA,
   проверит сплиты, запустит `run_baseline.py` и покажет лидерборд/графики.
4. Подробнее: [`notebooks/README.md`](notebooks/README.md).

---

## Документация

- [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — этапы Stage 1 → Stage 4 с чекбоксами и критериями выхода.
- [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md) — автообновляемый журнал запусков.
- [`docs/ANTI_LEAKAGE_RULES.md`](docs/ANTI_LEAKAGE_RULES.md) — правила group split и список запрещённых признаков.
- [`docs/DATA_SCHEMA.md`](docs/DATA_SCHEMA.md) — схема `player_match.parquet`, алиасы и описание demo-данных.
- [`configs/README.md`](configs/README.md) — описание YAML-конфигов.

## Тесты

```bash
python -m pytest tests -q
```

Покрытие: `test_splits.py` (отсутствие пересечения `match_id` между
train/val/test, k-fold, stability_eval чётность/хронология/когорта),
`test_evaluator.py` (все 5 групп на синтетике, leaderboard upsert, harness),
`test_features.py` (anti-leakage, препроцессинг, важность, тиры, adapt_schema),
`test_tracker.py` (артефакты, отчёт, авто-лог), `test_plots.py` (все графики),
`test_cpi_heuristic.py` (parity с `dashboard/app.py`).

---

## Лицензия и правовая информация

Исходный код проекта распространяется под [GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-only`). Copyright (c) 2026 Alexey Shamyna.

Код свободно доступен для тестирования, изучения, модификации и внесения PR при условии, что производные работы распространяются под той же лицензией и предоставляют полный соответствующий исходный код, в том числе при сетевом взаимодействии с пользователями (Раздел 13 AGPL-3.0).

Коммерческое или закрытое использование вне условий AGPL-3.0 без отдельного разрешения автора запрещено.

**Права Riot Games:** лицензия GNU AGPL-3.0 распространяется исключительно на собственный код проекта. Все игровые ассеты, названия, иконки, товарные знаки и данные League of Legends принадлежат Riot Games, Inc. и подчиняются политике Riot Games Legal Jibber Jabber и Riot Games API Terms. Любые производные работы с данными или ассетами Riot Games также обязаны соблюдать правила Riot Games.

lol-ml-cpi-analyzer was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games. Riot Games does not endorse or sponsor this project.
