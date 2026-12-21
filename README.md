# lol-ml-cpi-analyzer

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](requirements.txt)
[![Tests](https://github.com/Clepfeed/lol-ml-cpi-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/Clepfeed/lol-ml-cpi-analyzer/actions/workflows/tests.yml)

**Исследовательская лаборатория для честной оценки индивидуального мастерства
игроков League of Legends без Ground Truth.** Здесь нет «правильного рейтинга»
игрока: вместо этого мы проверяем, можно ли построить скор, который
одновременно предсказывает победу, разделяет ранги, стабилен между половинами
матчей игрока, не зависит от тиммейтов и воспроизводит teacher-модель.

Репозиторий показывает не только финальные числа, но и весь процесс:
гипотезу, строгий сплит по матчам, анти-лизинговые признаки, единый
Validation Harness на 5 групп метрик, воспроизводимые прогоны, графики и
исследование scaling-кривых.

> **Данные из коробки.** Если реального `data/player_match.parquet` нет,
> `python run_baseline.py` генерирует синтетический
> `data/demo_player_match.parquet` и явно помечает все результаты как
> `SYNTHETIC DEMO`. Рядом в `data/` можно положить только этот demo-файл и
> агрегированные метаданные — реальные датасеты в публичный репозиторий не
> попадают.

---

## Содержание

- [Зачем нужен этот проект](#зачем-нужен-этот-проект)
- [Пайплайн](#пайплайн)
- [5 групп метрик](#5-групп-метрик)
- [Результаты Stage 1 на реальных данных](#результаты-stage-1-на-реальных-данных)
- [Синтетическое демо (SYNTHETIC DEMO)](#синтетическое-демо-synthetic-demo)
- [Графики](#графики)
- [How to run](#how-to-run)
- [API: оценить свою модель](#api-оценить-свою-модель)
- [Структура репозитория](#структура-репозитория)
- [Дорожная карта: Stage 1 → Stage 4](#дорожная-карта-stage-1--stage-4)
- [Связанные проекты](#связанные-проекты)
- [Документация](#документация)
- [Data & Legal](#data--legal)

---

## Зачем нужен этот проект

В League of Legends нет разметки «индивидуальное мастерство за матч». Есть
исход матча, ранг игрока и статистика, но:

- победа сильно зависит от команды, поэтому win-метрики легко «читают»
  командные и end-of-game признаки вместо личного вклада;
- ранг — редкая и зашумлённая метка, а не прямой ответ;
- статистика одного матча нестабильна, поэтому важна воспроизводимость скора
  между независимыми половинами игр игрока;
- тиммейты разделяют с игроком часть матчевого контекста, поэтому честный
  индивидуальный скор не должен сильно коррелировать со средним скором
  тиммейтов.

Поэтому здесь оценивается сразу **5 групп метрик**, а не одна цифра. Это
защищает от красивых, но бесполезных результатов: например, модель может
иметь `win_roc_auc ≈ 0.985` и при этом почти полностью зависеть от команды
(`teammate_corr ≈ 0.96–0.97`) и быть нестабильной между половинами игр
(`split_half_r ≤ 0.20`).

---

## Пайплайн

```mermaid
flowchart LR
    RIOT["Riot API"] --> FACTORY["Приватная data factory<br/>lol-datataker"]
    FACTORY --> PM["player_match.parquet"]
    FACTORY --> M10["match_10p.parquet"]
    FACTORY --> TF["timeline_frames.parquet"]
    FACTORY --> TE["timeline_events.parquet"]
    PM --> LAB["ml_lab<br/>lol-ml-cpi-analyzer"]
    M10 --> LAB
    TF --> LAB
    TE --> LAB
    LAB --> LB["reports/leaderboard.csv"]
    LAB --> FIGS["reports/figures/*.png"]
    LAB --> EXP["experiments/<br/>reports, metrics, configs"]
    LB --> DASH["lol-match-analytics<br/>dashboard + CPI"]
```

Коротко:

1. **Riot API** — источник сырых матчей и таймлайнов.
2. **`lol-datataker`** — приватная data factory: краулер, нормализация,
   сборка 4 Parquet-таблиц (`player_match`, `match_10p`, `timeline_frames`,
   `timeline_events`). В публичный доступ не входит.
3. **`ml_lab` (этот репозиторий)** — строгие сплиты по `match_id`,
   анти-лизинговые признаки, Benchmark #0 (эвристический CPI), baseline-модели,
   scaling study, Validation Harness и графики.
4. **`lol-match-analytics`** — публичный дашборд и CPI
   (`dashboard/cpi.py`, `dashboard/app.py`); продуктовая витрина для игрока.

Публичный репозиторий содержит код, синтетический demo-датасет, небольшие
агрегированные метаданные, CSV/JSON-отчёты и графики. Реальные Parquet-файлы,
`*.joblib` и `experiments/**/artifacts/*.parquet` исключены через `.gitignore`.

---

## 5 групп метрик

Все модели проходят один и тот же `ValidationHarness` (`src/evaluator.py`) и
пишут результат в единый `reports/leaderboard.csv`.

| # | Группа | Колонки лидерборда | Что проверяет |
|---|---|---|---|
| 1 | **Win / калибровка** (test) | `win_roc_auc`, `win_logloss`, `win_brier` | Насколько `win_prob` предсказывает победу и откалибрована. Для CPI вероятность получается Platt-калибровкой, обученной только на train. |
| 2 | **Rank Discrimination** (test) | `rank_spearman`, `adjacent_tier_auc` | Spearman среднего скора игрока с рангом `Iron=1 … Challenger=10` и средний попарный ROC-AUC для соседних тиров. |
| 3 | **Split-Half Stability** | `split_half_r`, `split_half_spearman` | Корреляция средних скоров игрока на чётных и нечётных по хронологии играх когорты `stability`. |
| 4 | **Teammate Independence** | `teammate_corr` | Корреляция скора игрока со средним скором его тиммейтов. Чем ближе к 0, тем меньше скор «подсматривает» за команду. |
| 5 | **Teacher Fidelity** (Student) | `teacher_fidelity_r2`, `teacher_fidelity_spearman` | Насколько Student воспроизводит `teacher_score`. Для не-Student моделей — `—`. |

Дополнительно фиксируются `timestamp`, `run_id`, `experiment_name`,
`model_name`, `model_type`, `data_source`, `dataset_tag`, размеры сплитов,
`note`, путь к отчёту и каталогу эксперимента.

**Строгий сплит.** `GroupShuffleSplit` по `match_id` выделяет test, затем
`StratifiedGroupKFold` по `match_id` делит оставшиеся матчи на train/val; все
10 строк одного матча всегда находятся в одном сплите. Для Stage 1
используется замороженный `configs/pinned_eval_ids.json`: **test 1000 матчей /
10 000 строк, val 500 / 5 000, train 3182 / 31 820, stability 848 матчей /
34 игрока**.

**Анти-лизинг.** `src/features.py` автоматически отбрасывает `win` и его
производные, `lp_*`, `cpi*`, `teacher_*`, идентификаторы, `tier`/`player_rank`,
кросс-матчевые агрегаты и late-game снапшоты `*_at_31`. Подробности —
в [`docs/ANTI_LEAKAGE_RULES.md`](docs/ANTI_LEAKAGE_RULES.md).

---

## Результаты Stage 1 на реальных данных

**Снимок:** 21.12.2026, `euw1`, **5 530 матчей / 55 300 строк**, 10 тиров,
патчи 16.24 и 16.23, когорты `stratified` 4 424 и `stability` 1 106.
Оценка — на замороженном Pinned Eval Set (test = 1 000 матчей / 10 000 строк).
Полный отчёт и sanity check: [`docs/STAGE1_REAL_BASELINE_REPORT.md`](docs/STAGE1_REAL_BASELINE_REPORT.md).
Исходная таблица: [`reports/leaderboard.csv`](reports/leaderboard.csv).

| Модель | `win_roc_auc` | `win_logloss` | `win_brier` | `rank_spearman` | `adjacent_tier_auc` | `split_half_r` | `split_half_spearman` | `teammate_corr` | `teacher_fidelity_r2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `benchmark_0_cpi_heuristic` (Benchmark #0) | 0.7698 | 0.5741 | 0.1954 | **0.1476** | **0.5157** | **0.7157** | **0.7085** | **0.3650** | — |
| `baseline_logreg` | 0.9849 | 0.1573 | **0.0461** | 0.0570 | 0.5074 | 0.2020 | 0.1694 | 0.9626 | — |
| `baseline_lightgbm` | **0.9854** | **0.1555** | 0.0479 | 0.0325 | 0.5040 | 0.0995 | 0.1040 | 0.9704 | — |

> В каждой колонке выделено лучшее значение; для `teammate_corr` лучшее —
> ближайшее к нулю. `teacher_fidelity_*` пусты, потому что Student-модели ещё
> нет (`fidelity_reason = "no_teacher_scores"`).

### Что показывают результаты

- **Win-метрики и мастерство — не одно и то же.** LogReg и LightGBM почти
  идеально предсказывают победу (`ROC-AUC ≈ 0.985`), но их
  `rank_spearman` всего 0.03–0.06, а `adjacent_tier_auc` практически равен
  случайному угадыванию (0.504–0.507).
- **ML-модели читают команду и конец игры.** `teammate_corr` у них
  0.96–0.97: скор игрока почти повторяет скор его тиммейтов. В топе важности
  LightGBM доминируют командные и end-of-game признаки (`team_bounties_total`,
  `kda`, `turret_plates_taken`, `gpm`, `team_gold_pct` и т.п.).
- **Стабильность важнее красивого AUC.** `split_half_r` у LogReg/LightGBM
  0.20/0.10, тогда как эвристический CPI даёт 0.72 — его скор гораздо лучше
  воспроизводится на независимых половинах игр одного игрока.
- **У CPI обратная проблема.** Он стабилен и заметно менее зависим от
  тиммейтов (0.365), но слабее по win-метрикам (AUC 0.770) и слабо разделяет
  ранги (`rank_spearman` 0.148). Поэтому слепо заменять ML на CPI тоже нельзя.
- **Вывод для следующих этапов.** Нужны признаки, которые описывают личный
  вклад игрока в раннем темпе матча, а не итоговый командный результат:
  ранние diff-метрики, причинные/контекстные признаки, устойчивые
  out-of-fold предсказания и отдельная проверка на `teammate_corr` и
  `split_half_r`. Модель, которая улучшает только `win_roc_auc`, не считается
  прогрессом.

**Scaling study** (`snap_4_2k`, 500 / 1 000 / 3 182 train-матча; LogReg,
LightGBM и CPI-reference) показывает, что простое увеличение train-выборки
почти не улучшает стабильность и независимость от тиммейтов. Полная таблица —
[`reports/scaling_snap_4_2k.csv`](reports/scaling_snap_4_2k.csv), график —
[`reports/figures/scaling_curves.png`](reports/figures/scaling_curves.png).

**Известное ограничение снимка.** В `reports/validation_report.json` зафиксирован
`ok = false` из-за 3 матчей с ролью `UNKNOWN` (24 null role-slot в
`match_10p`); это честно отражено в Stage 1 отчёте и не скрывается.

---

## Синтетическое демо (SYNTHETIC DEMO)

> **ВНИМАНИЕ: `SYNTHETIC DEMO`.** Числа ниже получены на специально
> сгенерированном `data/demo_player_match.parquet` (1 100 матчей / 11 000
> строк) и **не описывают реальных игроков**. Они нужны только для проверки
> работоспособности пайплайна «из коробки» и smoke-тестов.

| Модель | `win_roc_auc` | `win_logloss` | `win_brier` | `rank_spearman` | `adjacent_tier_auc` | `split_half_r` | `split_half_spearman` | `teammate_corr` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `benchmark_0_cpi_heuristic` | 0.7639 | 0.5782 | 0.1976 | 0.7350 | 0.6095 | 0.9643 | 0.9643 | 0.3167 |
| `baseline_logreg` | 0.9951 | 0.0836 | 0.0231 | 0.1720 | 0.5130 | 0.0236 | 0.0389 | 0.9414 |
| `baseline_lightgbm` | 0.9932 | 0.1038 | 0.0300 | 0.1809 | 0.5146 | -0.0056 | 0.0063 | 0.9237 |

Эти три прогона (`experiments/20261220_*`) — исторические демо-артефакты.
Они сохранены как есть; в их `config.json`/`report.md` могут встречаться
локальные пути машины, на которой выполнялся запуск. Актуальные реальные
результаты лежат в `experiments/20261221_*`, а сводка по всем запускам —
в [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md).

---

## Графики

Сравнение baseline-моделей по группам метрик:

![Сравнение моделей на лидерборде](reports/figures/01_baseline_logreg_lgbm/leaderboard_comparison.png)

Распределение CPI по тирам (Benchmark #0):

![Распределение CPI по тирам](reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_score_distribution.png)

Калибровка вероятности победы у LogisticRegression:

![Калибровка LogisticRegression](reports/figures/01_baseline_logreg_lgbm/baseline_logreg_calibration.png)

Топ-20 признаков LightGBM — видно доминирование командных и end-of-game
признаков:

![Топ-20 признаков LightGBM](reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_top20_features.png)

Scaling-кривые (`snap_4_2k`):

![Scaling curves](reports/figures/scaling_curves.png)

Все графики лежат в [`reports/figures/`](reports/figures/), а полный список
для каждого запуска — в `reports/figures/<experiment>/` и
`experiments/<run_id>_<model>/figures.json`.

---

## How to run

Требуется Python 3.11+ (CI проверяет 3.11 и 3.12). Riot API key и доступ к
интернету для тестов не нужны.

```bash
git clone https://github.com/Clepfeed/lol-ml-cpi-analyzer.git
cd lol-ml-cpi-analyzer

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:     source .venv/bin/activate
pip install -r requirements.txt

# Baseline «из коробки»: на синтетическом demo, если реального parquet нет
python run_baseline.py

# Только Benchmark #0 (эвристический CPI)
python run_baseline.py --heuristic-only

# На реальном player_match.parquet
python run_baseline.py --data path/to/player_match.parquet

# Scaling study (по умолчанию шаги 500, 1000, 2500, ... если хватает train)
python run_scaling_study.py

# Тесты
python -m pytest tests -q
```

После запуска `run_baseline.py` обновляются/создаются:

- `reports/leaderboard.csv` — единый лидерборд;
- `reports/figures/00_cpi_benchmark/` и `reports/figures/01_baseline_logreg_lgbm/` — графики;
- `experiments/{run_id}_{model}/` — `config.json`, `metrics.json`, `figures.json`, `report.md`;
- `docs/EXPERIMENTS_LOG.md` — автообновляемый журнал запусков.

В CI (`.github/workflows/tests.yml`) тесты запускаются на Python 3.11 и 3.12.
Parity-тест CPI автоматически подхватывает соседний репозиторий
`../lol-match-analytics/dashboard/cpi.py`, если он есть локально, и корректно
пропускается (`skip`) в одиночном клоне.

---

## API: оценить свою модель

Любую модель (эвристику, LogReg, нейросеть, Student) можно прогнать через тот
же harness:

```python
from src.evaluator import ValidationHarness

harness = ValidationHarness(seed=42)
result = harness.evaluate(
    model_name="my_model",
    eval_df=test_df,              # test-строки с исходным индексом df
    scores=my_score,              # ranking score (например, 0..100)
    win_prob=my_win_prob,         # P(win) 0..1, опционально
    teacher_scores=teacher_scores,# опционально, для Student
    model_type="student",
    experiment_name="03_student_distill",
    note="My model",
    update_table=True,            # upsert в reports/leaderboard.csv
)
print(result.metrics)
```

Для полноценного запуска с графиками, трекером и артефактами используйте
`harness.run(...)`; описание артефактов и формат отчётов — в
[`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) и [`src/tracker.py`](src/tracker.py).

---

## Структура репозитория

```text
lol-ml-cpi-analyzer/
├── .github/workflows/tests.yml        # CI: Python 3.11 и 3.12
├── configs/
│   ├── 00_cpi_benchmark.yaml          # split + калибровка Benchmark #0
│   ├── 01_baseline_logreg.yaml        # признаки + гиперпараметры LogReg
│   ├── 01_baseline_lgbm.yaml          # признаки + гиперпараметры LightGBM
│   ├── pinned_eval_ids.json           # замороженный Pinned Eval Set
│   └── README.md
├── data/
│   ├── demo_player_match.parquet      # SYNTHETIC DEMO (публичный)
│   ├── snapshot_meta.json             # агрегированные метаданные снимка
│   └── README.md                      # какие файлы можно коммитить
├── docs/
│   ├── STAGE1_REAL_BASELINE_REPORT.md # полный отчёт Stage 1
│   ├── EXPERIMENT_PLAN.md             # Stage 1 → Stage 4 с критериями выхода
│   ├── EXPERIMENTS_LOG.md             # журнал запусков
│   ├── ANTI_LEAKAGE_RULES.md          # group split и запрещённые признаки
│   └── DATA_SCHEMA.md                 # схема player_match и адаптация колонок
├── experiments/<run_id>_<model>/      # конфиги, метрики, отчёты запусков
├── notebooks/
│   ├── 00_colab_setup_and_eda.ipynb   # Colab + EDA + harness
│   └── README.md
├── reports/
│   ├── leaderboard.csv                # единый лидерборд
│   ├── scaling_snap_4_2k.csv          # scaling study
│   ├── validation_report.json         # проверка целостности снимка
│   └── figures/                       # PNG-графики
├── src/
│   ├── cpi_heuristic.py               # Benchmark #0: копия CPI v2.0
│   ├── data.py                        # поиск parquet, adapt_schema, demo
│   ├── splits.py                      # GroupShuffleSplit / StratifiedGroupKFold / pinned
│   ├── features.py                    # anti-leakage, препроцессинг, importance
│   ├── evaluator.py                   # Validation Harness: 5 групп метрик + leaderboard
│   ├── plotting.py                    # все графики (matplotlib, Agg)
│   ├── tracker.py                     # experiments/ + docs/EXPERIMENTS_LOG.md
│   ├── stability.py                   # out-of-fold предсказания для stability
│   ├── config.py / common.py          # YAML-конфиги, пути, утилиты
├── tests/                             # pytest: splits, evaluator, features, tracker, plots, CPI parity
├── run_baseline.py                    # one-command baseline: CPI + LogReg/LightGBM + отчёты
├── run_scaling_study.py               # scaling study
├── 01_baseline_logreg_lgbm.py         # чистый скрипт эксперимента 01
├── requirements.txt
└── LICENSE
```

---

## Дорожная карта: Stage 1 → Stage 4

Полный план с чекбоксами и критериями выхода:
[`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md).

- [x] **Stage 1 — Baseline и Validation Harness (сделан).**
  CPI Benchmark #0, LogReg и LightGBM на Pinned Eval Set, строгий сплит по
  `match_id`, анти-лизинг, 5 групп метрик, единый лидерборд, графики,
  scaling study и первый содержательный sanity check на 5 530 реальных матчах.
- [ ] **Stage 2 — Tabular, explainable и causal-модели.**
  TabPFN, EBM (ExplainableBoostingClassifier), EconML, xG-резидуалы и
  причинные/контекстные признаки раннего темпа матча; цель — снизить
  `teammate_corr` и поднять `split_half_r` без потери качества ранжирования.
- [ ] **Stage 3 — Sequence / Timeline / Graph.**
  Deep-VAEP, Set-Transformer и GATv2 на таймлайнах и взаимодействиях игроков;
  Eval Bar вероятности победы по минутам и Student-дистилляция с метриками
  `teacher_fidelity_*`.
- [ ] **Stage 4 — Symbolic regression и LUPI-дистилляция в дашборд.**
  SIDO, PySR и LUPI-дистилляция в продуктовую витрину
  `lol-match-analytics`, model card, калиброванные `win_prob` и устойчивые
  скоры для отображения игроку.

---

## Связанные проекты

| Проект | Роль | Доступ |
|---|---|---|
| [`lol-ml-cpi-analyzer`](https://github.com/Clepfeed/lol-ml-cpi-analyzer) | эта ML-лаборатория: эксперименты, Validation Harness, лидерборд и графики | публичный |
| [`lol-match-analytics`](https://github.com/Clepfeed/lol-match-analytics) | публичный дашборд игрока и CPI (`dashboard/cpi.py`, `dashboard/app.py`); витрина продукта | публичный |
| [`lol-match-analytics Wiki`](https://github.com/Clepfeed/lol-match-analytics/wiki) | документация и пояснения к дашборду и CPI | публичный |
| `lol-datataker` | приватная data factory: краулер Riot API, parquet-сборка | приватный, не распространяется |

---

## Документация

- [`docs/STAGE1_REAL_BASELINE_REPORT.md`](docs/STAGE1_REAL_BASELINE_REPORT.md) — реальный Stage 1: снимок, сплиты, метрики, scaling study, ограничения.
- [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) — план Stage 1 → Stage 4 и критерии выхода.
- [`docs/EXPERIMENTS_LOG.md`](docs/EXPERIMENTS_LOG.md) — журнал всех запусков (включая исторические `SYNTHETIC DEMO`).
- [`docs/ANTI_LEAKAGE_RULES.md`](docs/ANTI_LEAKAGE_RULES.md) — почему split по `match_id` и какие признаки запрещены.
- [`docs/DATA_SCHEMA.md`](docs/DATA_SCHEMA.md) — схема `player_match.parquet`, алиасы и demo-данные.
- [`configs/README.md`](configs/README.md) — описание YAML-конфигов.
- [`notebooks/README.md`](notebooks/README.md) — запуск Colab/Jupyter ноутбука.
- [`data/README.md`](data/README.md) — что можно и нельзя коммитить в `data/`.

---

## Data & Legal

### Данные

Реальные датасеты (`data/player_match.parquet`, `data/match_10p.parquet`,
`data/timeline_frames.parquet`, `data/timeline_events.parquet`), обученные
модели (`*.joblib`) и артефакты предсказаний (`experiments/**/artifacts/*.parquet`)
**не распространяются** из-за размера и ограничений Riot Games API policy.
Они перечислены в `.gitignore` и не должны коммититься.

В публичном репозитории остаются только:

- синтетический `data/demo_player_match.parquet` (помечен `SYNTHETIC DEMO`);
- агрегированные метаданные снимка `data/snapshot_meta.json`;
- агрегированные метрики, конфиги, CSV/JSON-отчёты, графики и замороженные ID
  сплитов.

Никакие ключи Riot API, `.env`, `params.txt` и персональные данные игроков в
репозиторий не добавляются.

### Riot Games Fan Content Disclaimer

`lol-ml-cpi-analyzer` was created under Riot Games' "Legal Jibber Jabber"
policy using assets owned by Riot Games. Riot Games does not endorse or sponsor
this project.

Права на League of Legends, имена персонажей, товарные знаки и игровые данные
принадлежат Riot Games, Inc. Лицензия проекта распространяется только на
собственный код репозитория и не предоставляет прав на ассеты Riot Games.

### Лицензия

Исходный код проекта распространяется под
[GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-only`).
Copyright (c) 2026 Alexey Shamyna.

Производные работы и сетевое использование должны соблюдать условия
AGPL-3.0, включая предоставление соответствующего исходного кода. Коммерческое
или закрытое использование вне условий AGPL-3.0 без отдельного разрешения
автора не допускается.
