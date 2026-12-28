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
- [Stage 2 / 2.5 на полном 20k-снапшоте](#stage-2--25-на-полном-20k-снапшоте)
- [Stage 2.6: диагностика, AFK-фильтр и ранние timeline-признаки](#stage-26-диагностика-afk-фильтр-и-ранние-timeline-признаки)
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
| 3 | **Split-Half Stability** | `split_half_r`, `split_half_spearman` | Корреляция средних скоров игрока на чётных и нечётных по хронологии играх когорты `stability`. Дополнительно в `details["stability_diagnostics"]` и лидерборде: `within_player_win_auc` / `within_player_on_role_win_auc` (личный ROC-AUC побед vs поражений игрока, всего и на мейн-роли), `within_player_score_std`, `on_role_split_half_r` / `on_role_split_half_spearman`, `autofill_rate_pct` и `autofill_score_delta` (разброс и стабильность без автофиллов). |
| 4 | **Teammate Independence** | `teammate_corr`, `within_tier_teammate_corr` | Корреляция скора игрока со средним скором его тиммейтов (без самого игрока). `within_tier_teammate_corr` дополнительно вычитает средний скор по `tier_label` (убирает общий тир матча) и показывает истинную независимость от силы команды в конкретном матче. В `details` пишутся `player_rank_spearman` (Spearman среднего скора игрока за stability-игры `>=20` с его `tier_numeric`), `player_rank_spearman_by_role` / `player_rank_spearman_role_adjusted`, `player_rank_spearman_skill_head` и `player_rank_spearman_dual_head`, а также `test_no_afk` — метрики на test-срезе без матчей с `had_afk_teammate == True` хотя бы у одного игрока. |
| 5 | **Teacher Fidelity** (Student) | `teacher_fidelity_r2`, `teacher_fidelity_spearman` | Насколько Student воспроизводит `teacher_score`. Для не-Student моделей — `—`. |

Дополнительно фиксируются `timestamp`, `run_id`, `experiment_name`,
`model_name`, `model_type`, `data_source`, `dataset_tag`, размеры сплитов,
`note`, путь к отчёту и каталогу эксперимента.

**Строгий сплит.** `GroupShuffleSplit` по `match_id` выделяет test, затем
`StratifiedGroupKFold` по `match_id` делит оставшиеся матчи на train/val; все
10 строк одного матча всегда находятся в одном сплите. Замороженный
`configs/pinned_eval_ids.json` на 20k-снапшоте: **test 1 000 матчей / 10 000
строк и val 500 / 5 000 не менялись с Stage 1**; `stability_match_ids`
обновлены до **3 408 матчей / 151 игрока** (`>=20` игр, когорта `stability`);
все 4 000 матчей когорты `stability` изолированы от train (включая 592 матча
игроков с `<20` играми), поэтому **train = 14 497 строго `stratified` матчей /
144 970 строк** (`0` строк с неизвестной ролью).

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

**Scaling study** (исторический `snap_4_2k`: 500 / 1 000 / 3 182 train-матча)
показывает, что простое увеличение train-выборки почти не улучшает
стабильность и независимость от тиммейтов. Полная таблица —
[`reports/scaling_snap_4_2k.csv`](reports/scaling_snap_4_2k.csv); актуальный
прогон на 20k — [`reports/scaling_snap_20k.csv`](reports/scaling_snap_20k.csv)
и график [`reports/figures/scaling_curves.png`](reports/figures/scaling_curves.png).

**Известное ограничение снимка 5.5k.** В `reports/validation_report.json`
зафиксирован `ok = false` из-за 3 матчей с ролью `UNKNOWN` (24 null role-slot
в `match_10p`); на 20k-снапшоте invalid-role матчи отфильтрованы
(`invalid_role_matches_filtered = 3`), роли в `player_match.parquet` все
валидны.

---

## Stage 2 / 2.5 на полном 20k-снапшоте

**Снимок:** 27.12.2026, `euw1`, **19 997 матчей / 199 970 строк** (10 игроков
на матч; `stratified` 15 997 матчей / 159 970 строк, `stability` 4 000 / 40 000;
10 тиров; 0 UNKNOWN-ролей). Полный отчёт:
[`docs/STAGE2_5_20K_REPORT.md`](docs/STAGE2_5_20K_REPORT.md).
Сводка: [`reports/stage2_5_summary.json`](reports/stage2_5_summary.json).

**Что сделано в Stage 2.5:**

- `configs/pinned_eval_ids.json`: test/val не тронуты; `stability` расширен
  до 151 игрока / 3 408 матчей; вся когорта `stability` изолирована от train.
- Убраны скрытые утечки `has_team_bounties` / missing-indicator
  `team_bounties_presence_pct` (нейтральная импутация `50.0`); добавлен
  ранний чистый режим `clean_individual_early` (без `turret_dpm` и итоговых
  `bounties_*`) и 19 новых очищенных early/process-признаков;
  `my_lane_support_balance_15_pct` включён в конфаундеры `OOFResidualizer`.
- `src/evaluator.py`: новая метрика `within_tier_teammate_corr` и
  `player_rank_spearman` в `details` (старый `teammate_corr` сохранён).
- Установлены и использованы `interpret` (EBM) и `shap` (TreeSHAP для Impact и
  Skill голов), повторён Double ML аудит на 144 970 строках.
- Выполнен полный Data Scaling Study на 20k.

| Модель (test = 1 000 матчей / 10 000 строк) | Win ROC-AUC | LogLoss | Brier | Rank ρ | Adj-Tier AUC | Split-Half r | Split-Half ρ | Teammate corr | Within-tier mate corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark #0 CPI (20k) | 0.7698 | 0.5742 | 0.1954 | 0.1476 | 0.5157 | 0.5714 | 0.5636 | 0.3650 | 0.3419 |
| Stage 1 leaky LogReg (20k) | 0.9900 | 0.1280 | 0.0378 | 0.0493 | 0.5062 | 0.1729 | 0.2120 | 0.9616 | 0.9615 |
| Stage 1 leaky LightGBM (20k) | 0.9904 | 0.1312 | 0.0392 | 0.0230 | 0.5031 | 0.1364 | 0.1903 | 0.9732 | 0.9732 |
| 2A clean LogReg | 0.9363 | 0.3225 | 0.0980 | -0.0059 | 0.5002 | 0.1244 | 0.1577 | 0.8377 | 0.8377 |
| 2A clean LightGBM | 0.9547 | 0.2752 | 0.0852 | 0.0005 | 0.5007 | 0.1049 | 0.1363 | 0.8859 | 0.8859 |
| 2A early-clean LogReg | 0.9315 | 0.3343 | 0.1025 | -0.0098 | 0.5000 | 0.1163 | 0.1395 | 0.8172 | 0.8171 |
| 2A early-clean LightGBM | 0.9446 | 0.3029 | 0.0947 | -0.0039 | 0.5003 | 0.1191 | 0.1426 | 0.8393 | 0.8393 |
| EBM (early-clean) | 0.9388 | 0.3165 | 0.0987 | -0.0093 | 0.5001 | 0.0770 | 0.1172 | 0.8272 | 0.8272 |
| 2B Residual xG (early-clean) | 0.9048 | 0.3906 | 0.1244 | 0.0218 | 0.5032 | 0.1575 | 0.1838 | 0.7629 | 0.7625 |
| **2C Dual-Head Skill+Impact** | 0.7866 | 0.5582 | 0.1887 | **0.5114** | **0.5601** | **0.8984** | **0.8947** | 0.7351 | 0.6036 |

- **Skill Head** — ключевой результат по честности ранжирования:
  `within_tier_teammate_corr` падает с **0.7026 (raw) до 0.1276 (< 0.25)**
  после вычитания среднего по тиру. Историческое `player_rank_spearman = 0.0736`
  у Dual-Head было **багом выравнивания** в диагностике (см. Stage 2.6 ниже):
  на том же артефакте Stage 2.5 корректное значение — **0.8950**
  (role-adjusted 0.8911).
- **2C alpha** выбран Парето-критерием на val: среди `alpha ∈
  {0.2..0.7}` с `val_win_roc_auc >= 0.78` максимум `val_rank_spearman`
  (tie-break min `|within_tier_teammate_corr|`) → **alpha_impact = 0.50**
  (val AUC 0.8013, rank ρ 0.5110). У win-предиктивного Impact/Dual-Head
  within-tier корреляция остаётся 0.6036, потому что исход матча общий для
  всех 5 тиммейтов (осознанный компромисс, см. отчёт).
- **EBM / TreeSHAP / Double ML:** EBM classifier Win AUC 0.9388; EBM skill
  regressor corr with tier 0.7157; TreeSHAP топ Impact — `resid_plates_diff`,
  `deaths_before_obj_per_30m`, `dead_time_pct`; топ Skill — `cspm`,
  `wards_cleared_per_m`, `max_cs_adv_lane_opp`; новый
  `hoarding_1400g_minutes_pct` в DML даёт **+5.48 п.п.** (тот же знак, что
  старый `gold_unspent_at_death_avg` +7.70 п.п.), а
  `my_lane_support_balance_15_pct` незначим (+0.08 п.п., CI пересекает 0).
- **Scaling 20k** (500 / 1 000 / 2 500 / 5 000 / 10 000 / 14 000 / 14 497):
  leaky baseline AUC 0.985→0.990 с `teammate_corr` 0.95–0.97; ранний чистый
  LightGBM 0.933→0.945, Split-Half r 0.171→0.099 — scaling win-моделей
  насыщается и не лечит командную зависимость.

---

## Stage 2.6: диагностика, AFK-фильтр и ранние timeline-признаки

**Дата:** 28.12.2026. **Отчёт:** [`docs/STAGE2_6_REPORT.md`](docs/STAGE2_6_REPORT.md);
сводка: [`reports/stage2_6_summary.json`](reports/stage2_6_summary.json).
Тот же замороженный `configs/pinned_eval_ids.json` (test 1 000 / val 500 /
stability 3 408 матчей, 151 игрок), единый прогон
`python 02c_stage2_6_skill_and_diag.py --data data\player_match.parquet --timeline data\timeline_frames.parquet`.

**Что сделано:**

- **Разгадка `player_rank_spearman = 0.0736`.** 151 stability-игрок
  распределён по всем 10 тирам и 5 ролям; причина — баг выравнивания в
  `compute_player_rank_spearman`: `df.index.isin(row_index).all()` для
  подвыборки всегда `False`, и код брал `row_pos` (позицию внутри stability-
  подвыборки) вместо меток `row_index` полного фрейма — ранги брались у чужих
  строк. Баг исправлен; добавлены `player_rank_spearman_by_role`,
  `player_rank_spearman_role_adjusted`, а также отдельные
  `player_rank_spearman_skill_head` и `player_rank_spearman_dual_head` в
  `details`. После исправления Stage 2.5 Dual-Head даёт **0.8950** (role-adjusted
  0.8911, по ролям 0.843–0.954), а не 0.0736.
- **AFK-фильтр train:** матчи, где хотя бы у одного игрока
  `had_afk_teammate == True`, исключены из train по `match_id` (по умолчанию;
  853 матча, train 14 497→13 644 / 144 970→136 440 строк). Test/val/stability
  pinned ID не менялись; в `details["test_no_afk"]` считается чистый test-срез
  (9 440 строк, исключено 56 AFK-матчей).
- **Timeline-признаки строго минут `1..15`** (`src/timeline_features.py`):
  `cs_at_5`, `cs_at_10`, `cs_at_15`, `xp_at_5/10/15`, `cs_diff_at_10/15`,
  `xp_diff_at_10/15` против оппонента по роли,
  `gold_hoarding_early_15_pct` (доля минут 5..15 с `current_gold >= 1300`),
  `roam_entropy_15` / `roam_zone_changes_15` (+ SUP/JG-scoped версии). Минута 0
  и кадры >15 отбрасываются до агрегации.
- **Role Z-score по train** (`src/role_features.py`) для `cspm`,
  `vision_per_m`, `wards_cleared_per_m`, `dpm`, `deaths_per_30m`,
  `lane_minions_first_10m`.
- **Техдолг:** убран `Pandas4Warning` в `update_leaderboard`; добавлен
  smoke-тест CLI `--refresh-stability-pin` на синтетическом parquet;
  синхронизированы `docs/EXPERIMENT_PLAN.md`, `docs/ANTI_LEAKAGE_RULES.md`.

| Модель Stage 2.6 (test 1 000 матчей) | Win AUC | Rank ρ | Adj-Tier AUC | Split-Half r | Within-tier mate corr | Player rank ρ |
|---|---:|---:|---:|---:|---:|---:|
| `stage26_skill_baseline` (Stage 2.5 skill, AFK-clean train) | — | 0.7215 | 0.6049 | 0.9679 | 0.1308 | 0.9115 |
| **`stage26_skill_enhanced`** (+timeline +role Z) | — | **0.7502** | **0.6129** | **0.9722** | **0.1267** | **0.9233** |
| `stage26_dual_head_baseline` | 0.7863 | 0.5132 | 0.5602 | 0.8999 | 0.6062 | 0.8963 |
| **`stage26_dual_head_enhanced`** | **0.7870** | **0.5317** | **0.5624** | **0.9108** | 0.6204 | **0.9103** |

Enhanced Skill Head: `rank_spearman` +0.029, `player_rank_spearman` +0.012,
`split_half_r` 0.9722, `within_tier_teammate_corr` 0.1267 (< 0.25);
`test_no_afk` — `rank_spearman` 0.7455, `within_tier` 0.1156. Топ новых
признаков по gain: `cs_at_15`, `wards_cleared_per_m_role_z`, `roam_entropy_15`,
`cs_diff_at_15`, `cspm_role_z`.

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

Scaling-кривые (`snap_20k`, 2×3 панели: Win AUC, Adj-Tier AUC, Rank ρ,
Split-Half r, teammate corr, within-tier teammate corr; Stage 1 baseline vs
Stage 2.5 early-clean + CPI reference):

![Scaling curves](reports/figures/scaling_curves.png)

Stage 2.5 сравнение моделей на 20k:

![Stage 2.5 comparison](reports/figures/02b_stage2_5_20k_and_ebm/leaderboard_comparison_stage2_5.png)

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

# Stage 2.5 (обновить только stability-блок pinned exam, test/val не меняются)
python -m src.splits --data path/to/player_match.parquet --refresh-stability-pin

# Stage 2.5 на 20k: clean/early-clean, residual xG, Dual-Head, EBM, TreeSHAP, Double ML
python 02b_stage2_5_20k_and_ebm.py --data path/to/player_match.parquet

# Stage 2.6: диагностика, AFK-фильтр, timeline 1..15 + role Z-score
python 02c_stage2_6_skill_and_diag.py --data path/to/player_match.parquet --timeline path/to/timeline_frames.parquet

# Scaling study (20k: baseline + Stage 2.5 early-clean + CPI reference)
python run_scaling_study.py --data path/to/player_match.parquet --dataset-tag snap_20k --steps 500 1000 2500 5000 10000 14000

# Тесты
python -m pytest tests -q
```

Для EBM и TreeSHAP установите `interpret` и `shap` (уже в `requirements.txt`);
скрипт Stage 2.5 корректно пропускает EBM, если `interpret` отсутствует.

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
│   ├── STAGE1_REAL_BASELINE_REPORT.md # полный отчёт Stage 1 (5.5k)
│   ├── STAGE2_CLEAN_SKILL_REPORT.md   # отчёт Stage 2 (5.5k)
│   ├── STAGE2_5_20K_REPORT.md         # полный отчёт Stage 2.5 (20k, EBM/TreeSHAP/DML/scaling)
│   ├── STAGE2_6_REPORT.md             # отчёт Stage 2.6: 0.0736→0.8950, AFK, timeline 1..15, role Z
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
│   ├── scaling_snap_4_2k.csv          # исторический scaling study (5.5k)
│   ├── scaling_snap_20k.csv           # scaling study (20k, baseline + Stage 2.5)
│   ├── stage2_5_summary.json          # сводка Stage 2.5
│   ├── stage2_5_causal_effects.csv    # Double ML аудит (20k)
│   ├── validation_report.json         # проверка целостности снимка
│   └── figures/                       # PNG-графики
├── src/
│   ├── cpi_heuristic.py               # Benchmark #0: копия CPI v2.0
│   ├── data.py                        # поиск parquet, adapt_schema, demo
│   ├── splits.py                      # GroupShuffleSplit / StratifiedGroupKFold / pinned
│   ├── features.py                    # anti-leakage, препроцессинг, importance
│   ├── timeline_features.py           # ранние timeline-признаки строго минут 1..15
│   ├── role_features.py               # role Z-score ключевых метрик (fit только train)
│   ├── evaluator.py                   # Validation Harness: 5 групп метрик + leaderboard
│   ├── plotting.py                    # все графики (matplotlib, Agg)
│   ├── tracker.py                     # experiments/ + docs/EXPERIMENTS_LOG.md
│   ├── stability.py                   # out-of-fold предсказания для stability
│   ├── config.py / common.py          # YAML-конфиги, пути, утилиты
├── tests/                             # pytest: splits, evaluator, features, tracker, plots, CPI parity
├── run_baseline.py                    # one-command baseline: CPI + LogReg/LightGBM + отчёты
├── run_scaling_study.py               # scaling study (baseline + Stage 2.5)
├── 01_baseline_logreg_lgbm.py         # чистый скрипт эксперимента 01
├── 02_stage2_clean_and_skill.py       # Stage 2 на 5.5k
├── 02b_stage2_5_20k_and_ebm.py        # Stage 2.5 на 20k: EBM/TreeSHAP/early-clean/DML
├── 02c_stage2_6_skill_and_diag.py     # Stage 2.6: timeline 1..15, role Z, AFK-фильтр, диагностика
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
- [x] **Stage 2 / 2.5 — Tabular, explainable и causal-модели (сделан).**
  Clean/early-clean признаки, residual-xG (`OOFResidualizer`), Dual-Head
  Skill+Impact (Парето-подбор alpha на val), EBM (`interpret`), TreeSHAP
  (`shap`), ручной Double ML аудит и полный Data Scaling Study на 20k;
  метрики `within_tier_teammate_corr` и `player_rank_spearman` в harness.
  Отчёты: [`docs/STAGE2_CLEAN_SKILL_REPORT.md`](docs/STAGE2_CLEAN_SKILL_REPORT.md)
  и [`docs/STAGE2_5_20K_REPORT.md`](docs/STAGE2_5_20K_REPORT.md).
- [x] **Stage 2.6 — Диагностика, AFK-фильтр и ранние timeline-признаки (сделан).**
  Исправлен баг выравнивания `player_rank_spearman` (0.0736 → 0.8950 на
  артефакте Stage 2.5), добавлены by-role/role-adjusted и head-level
  диагностики, `test_no_afk`, фильтр AFK-матчей из train, timeline-признаки
  строго минут 1..15 и role Z-score по train; enhanced Skill Head
  `rank_spearman = 0.7502`, `split_half_r = 0.9722`, `player_rank_spearman =
  0.9233`. Отчёт: [`docs/STAGE2_6_REPORT.md`](docs/STAGE2_6_REPORT.md).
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

- [`docs/STAGE1_REAL_BASELINE_REPORT.md`](docs/STAGE1_REAL_BASELINE_REPORT.md) — реальный Stage 1 (5.5k): снимок, сплиты, метрики, scaling study, ограничения.
- [`docs/STAGE2_CLEAN_SKILL_REPORT.md`](docs/STAGE2_CLEAN_SKILL_REPORT.md) — Stage 2 на 5.5k: clean features, residual xG, Dual-Head, Double ML.
- [`docs/STAGE2_5_20K_REPORT.md`](docs/STAGE2_5_20K_REPORT.md) — Stage 2.5 на 20k: 151 stability-игрок, early-clean, EBM, TreeSHAP, Double ML, scaling.
- [`docs/STAGE2_6_REPORT.md`](docs/STAGE2_6_REPORT.md) — Stage 2.6: разгадка `0.0736`, AFK-фильтр, timeline 1..15 + role Z, метрики Skill/Dual-Head.
- [`docs/STAGE2_6_FULL_REPORT.md`](docs/STAGE2_6_FULL_REPORT.md) — полный отчёт Stage 2.6 перед Stage 3: диагностика, все ключевые модели, within-player/on-role метрики, топ-15 признаков, критерии выхода.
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
