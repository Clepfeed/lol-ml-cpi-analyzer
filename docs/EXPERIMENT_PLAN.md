# План ML-экспериментов: Stage 1 → Stage 4

> **Цель лаборатории:** честно оценивать индивидуальное мастерство игрока
> League of Legends **без Ground Truth** — по предсказанию победы, различению
> рангов, стабильности и независимости от тиммейтов.
>
> **Единый бенчмарк:** `src/evaluator.py` → `reports/leaderboard.csv` +
> `reports/figures/{experiment}/…` + `experiments/{run_id}_{model}/…` +
> `docs/EXPERIMENTS_LOG.md`.
>
> **Текущий статус:** Stage 1, Stage 2, Stage 2.5 и Stage 2.6 выполнены.
> Stage 1 — на первом реальном снапшоте 5 530 матчей (21.12.2026), отчёт
> `docs/STAGE1_REAL_BASELINE_REPORT.md`. Stage 2 — на 5.5k
> (`docs/STAGE2_CLEAN_SKILL_REPORT.md`). Stage 2.5 — на полном 20k-снапшоте
> **19 997 матчей / 199 970 строк** (`data/player_match.parquet`, 27.12.2026):
> test 1 000 / val 500 матчей не изменялись; stability расширен до **151 игрока /
> 3 408 матчей**; train = **14 497 строго `stratified` матчей / 144 970 строк**
> (вся когорта stability изолирована). EBM, TreeSHAP, Double ML (6 факторов) и
> Data Scaling Study на 20k — в `docs/STAGE2_5_20K_REPORT.md`. Stage 2.6 —
> диагностика `player_rank_spearman` (баг выравнивания `0.0736` → `0.8950`),
> AFK-фильтр train, `test_no_afk` в `details`, ранние timeline-признаки
> (строго минуты `1..15`), role Z-score и сравнение Skill/Dual-Head до/после
> (`docs/STAGE2_6_REPORT.md`, `reports/stage2_6_summary.json`).
> Синтетический demo (`data/demo_player_match.parquet`) остаётся отдельно как
> smoke-датасет.

Легенда: `[x]` — готово, `[ ]` — запланировано / ждёт реальных данных.

---

## Stage 0. Инфраструктура ML-воркспейса (фундамент)

- [x] Структура репозитория `lol-ml-cpi-analyzer`: `configs/`, `src/`, `data/`, `reports/figures/`, `experiments/`, `docs/`, `notebooks/`, `tests/`
- [x] YAML-конфиги экспериментов: признаки, сплиты, гиперпараметры (`configs/*.yaml`)
- [x] `src/splits.py`: строгий `GroupShuffleSplit` (test) + `StratifiedGroupKFold` (train/val) по `match_id`, `make_group_kfold`, `assert_group_disjoint`, `make_stability_eval` (чётные/нечётные игры, `>=25` матчей по умолчанию; в pinned 20k-экзамене `>=20` игр, когорта `stability`), `make_pinned_splits` / `--refresh-stability-pin`
- [x] `src/features.py`: анти-лизинговый список колонок, авто-выбор признаков, `ColumnTransformer` (median impute, scaling, OneHot), извлечение важности признаков
- [x] `src/evaluator.py`: Validation Harness для любой модели — 5 групп метрик, `reports/leaderboard.csv`, `ValidationHarness.run`; `within_tier_teammate_corr`, `player_rank_spearman` (+ `by_role`/`role_adjusted`), `test_no_afk` в `details`
- [x] `src/stability.py`: строгие match-grouped out-of-fold предсказания для честной Split-Half Stability (`compute_oof_predictions`)
- [x] `src/timeline_features.py` и `src/role_features.py`: ранние timeline-признаки строго минут `1..15` и role Z-score по train
- [x] `src/plotting.py`: распределение по рангам, reliability diagram, Split-Half scatter, бар-чарт лидерборда, топ-20 признаков, шаблон Eval Bar таймлайна
- [x] `src/tracker.py`: локальный/Colab-трекер `experiments/{run_id}_{model}/` + авто-лог `docs/EXPERIMENTS_LOG.md`
- [x] Benchmark #0: скопированный эвристический CPI v2.0 (`src/cpi_heuristic.py`, parity-тест с `lol-match-analytics/dashboard/cpi.py`)
- [x] `run_baseline.py` и `01_baseline_logreg_lgbm.py` (LogisticRegression + LightGBM), проверены «из коробки»
- [x] Unit-тесты (`pytest`): splits, evaluator, features, tracker, plots, CPI parity
- [x] Colab-совместимость: `notebooks/00_colab_setup_and_eda.ipynb` + инструкция
- [x] Документация: `EXPERIMENT_PLAN.md`, `EXPERIMENTS_LOG.md`, `ANTI_LEAKAGE_RULES.md`, `DATA_SCHEMA.md`, `README.md`

---

## Stage 1. Честный бенчмарк и baseline-модели

**Цель:** зафиксировать единый сплит и точку отсчёта (Benchmark #0), убедиться,
что Validation Harness работает для эвристики и ML-моделей, и получить первые
честные метрики на реальных данных.

**Артефакты:** `reports/leaderboard.csv`, `reports/figures/00_cpi_benchmark/`,
`reports/figures/01_baseline_logreg_lgbm/`, записи в `docs/EXPERIMENTS_LOG.md`.

- [x] Benchmark #0: CPI v2.0 + Platt-калибровка на train → все 5 групп метрик
- [x] Эксперимент 01: `LogisticRegression` и `LightGBM` на не-leaky признаках
- [x] Один и тот же строгий сплит для CPI, LogReg и LightGBM (seed=42, 60/20/20)
- [x] Графики baseline: распределение скоров, калибровка, Split-Half, топ-20 признаков, шаблон таймлайна, лидерборд
- [x] Трекер: конфиг, `metrics.json`, `model.joblib`, предсказания, `feature_importance.csv`, `report.md`, лог экспериментов
- [x] Тесты на отсутствие пересечения `match_id` между train/val/test, отсутствие `tier`/`tier_numeric` в признаках, корректный `teammate_corr` (без самого игрока) и out-of-sample stability
- [x] Положить реальный `player_match.parquet` в `data/` и перезапустить `python run_baseline.py` (снапшот 5 530 матчей от 21.12.2026, запуск на Pinned Eval Set)
- [x] Зафиксировать реальные baseline-числа CPI / LogReg / LightGBM в `EXPERIMENTS_LOG.md` (заметка + дата + источник данных; см. также `docs/STAGE1_REAL_BASELINE_REPORT.md`)
- [x] Проверить, что `win_roc_auc` baseline-моделей не хуже CPI, а `teammate_corr` интерпретирован осознанно (AUC ML выше, но это красный флаг утечки финальных статов; `teammate_corr` ML 0.96–0.97 — хвалит за тиммейтов; CPI 0.365)
- [x] Зафиксировать версию/хеш датасета и коммит кода для воспроизводимости (SHA-256 и базовый коммит `d86087c` — в `docs/STAGE1_REAL_BASELINE_REPORT.md`)

**Критерии выхода из Stage 1:**
- [x] На реальных данных заполнены все 5 групп метрик для Benchmark #0 и хотя бы одной ML-модели (teacher_fidelity пусто — норма для не-Student; split_half предварительный: 34 игрока / 848 матчей)
- [x] `pytest` зелёный, `assert_group_disjoint` / `assert_pinned_disjoint` проходит
- [x] Ни один признак в `resolved_columns` не входит в `LEAKY_COLUMNS` (формально; семантическая утечка финальных статов вне списка `LEAKY_COLUMNS` зафиксирована как задача Stage 2)

---

## Stage 2. Feature Engineering, интерпретируемые модели и тюнинг

**Цель:** улучшить предсказание и ранжирование за счёт честных признаков и
интерпретируемых моделей, не сломав Split-Half стабильность и независимость от
тиммейтов.

**Артефакты:** `02_stage2_clean_and_skill.py`, `02b_stage2_5_20k_and_ebm.py`,
`02c_stage2_6_skill_and_diag.py`, обновлённый лидерборд,
EBM/TreeSHAP/каузальные графики и отчёты `STAGE2_CLEAN_SKILL_REPORT.md`,
`STAGE2_5_20K_REPORT.md`, `STAGE2_6_REPORT.md`.

- [x] Роле-специфичные и командно-относительные признаки (только из текущего матча): `my_lane_support_balance_15_pct`, lane presence JG/SUP, ранние tick/process-признаки, diff к оппоненту по позиции
- [ ] Causal-история игрока (rolling-признаки строго по прошлым матчам до текущего `game_start_timestamp`) с отдельным аудитом анти-лизинга
- [ ] `CatBoost` / `XGBoost` / tuned `LightGBM` (Optuna) — сравнение на одном сплите
- [x] `ExplainableBoostingClassifier` / `Regressor` (EBM, `interpret 0.7.8`) и TreeSHAP (`shap 0.51.0`) анализ; графики топ-20/15 признаков и важности для Impact/Skill голов
- [x] Калибровка вероятностей (Platt на train, проверка `win_brier` / `win_logloss`)
- [x] Модель ранжирования: многозадачная Dual-Head голова `Skill (tier) + Impact (win)` с Парето-подбором `alpha` на val
- [x] Аудит анти-лизинга: ревью `resolved_columns`, `teammate_corr`, `within_tier_teammate_corr`, `split_half_r`, удаление `has_team_bounties`/missing-indicator, ранний чистый режим
- [ ] Повторные seed-прогоны и доверительные интервалы метрик (частично: DML даёт 95% CI)

**Критерии выхода из Stage 2 / 2.5 (20k, test = 1000 матчей):**
- [x] `adjacent_tier_auc` и `rank_spearman` лучше baseline Stage 1 / CPI на реальных данных: Dual-Head `rank_spearman = 0.5114`, `adjacent_tier_auc = 0.5601` против 0.0325 / 0.5040 (Stage 1 LGBM) и 0.1476 / 0.5157 (CPI); `split_half_r = 0.8984` (≥ 0.6)
- [x] Честный аудит `teammate_corr`: добавлена `within_tier_teammate_corr`; Skill Head падает до **0.1276 (< 0.25)** после tier-demeaning, win-предиктивный Dual-Head остаётся 0.6036 (общий исход матча у тиммейтов — задокументировано)
- [x] Воспроизводимость: Pinned Eval Set (test/val неизменны), `pytest` зелёный, артефакты и графики сохранены

---

## Stage 2.5. Полный 20k-снапшот, EBM/TreeSHAP и Data Scaling (выполнен)

**Артефакты:** `02b_stage2_5_20k_and_ebm.py`, `run_scaling_study.py`,
`reports/stage2_5_summary.json`, `reports/stage2_5_causal_effects.csv`,
`reports/scaling_snap_20k.csv`, `reports/figures/scaling_curves.png`,
`docs/STAGE2_5_20K_REPORT.md`.

- [x] `configs/pinned_eval_ids.json`: test (1 000) и val (500) неизменны; `--refresh-stability-pin` обновил только `stability_match_ids` (848→3 408 матчей, 151 игрок ≥20 игр)
- [x] Изоляция всей когорты `stability` от train (включая 592 матча игроков <20 игр): train = 14 497 строго `stratified` матчей / 144 970 строк; 0 UNKNOWN-ролей
- [x] `within_tier_teammate_corr` и `player_rank_spearman` в `src/evaluator.py` (обратная совместимость и старый `teammate_corr` сохранены)
- [x] Доочистка фич: удалены `has_team_bounties` и missing-indicator; `team_bounties_presence_pct` → нейтральные `50.0`; ранний режим `clean_individual_early` без `turret_dpm`/итоговых `bounties_*`; 19 новых early/process-признаков; `my_lane_support_balance_15_pct` в конфаундерах `OOFResidualizer`
- [x] Обучены 2A (clean vs early-clean LogReg/LGBM), 2B (residual xG с новым конфаундером), 2C Dual-Head с Парето-подбором `alpha` (`val_win_roc_auc >= 0.78` → alpha=0.50)
- [x] Установлены `interpret` / `shap`; обучены EBM classifier/regressor, посчитан TreeSHAP для Impact и Skill голов
- [x] Double ML аудит на 144 970 строках / 14 497 матчах с 6 treatments, включая `hoarding_1400g_minutes_pct` (+5.48 п.п., тот же знак, что старый `gold_unspent_at_death_avg` +7.70 п.п.) и `my_lane_support_balance_15_pct` (+0.08 п.п., незначим)
- [x] Data Scaling Study на 20k: шаги 500 / 1 000 / 2 500 / 5 000 / 10 000 / 14 000 / 14 497 для Stage 1 baseline и Stage 2.5 early-clean моделей + CPI reference; обновлён `reports/figures/scaling_curves.png`
- [x] Синхронизированы `README.md`, `docs/EXPERIMENT_PLAN.md`, `docs/EXPERIMENTS_LOG.md`; добавлены тесты на `within_tier_teammate_corr`, `player_rank_spearman`, ранний режим и изоляцию stability

**Ключевые результаты Stage 2.5 (test 1000 матчей / 10 000 строк):**

| Модель | Win AUC | Rank ρ | Adj-Tier AUC | Split-Half r | Teammate corr | Within-tier corr |
|---|---:|---:|---:|---:|---:|---:|
| CPI (20k) | 0.7698 | 0.1476 | 0.5157 | 0.5714 | 0.3650 | 0.3419 |
| Stage 1 leaky LGBM (20k) | 0.9904 | 0.0230 | 0.5031 | 0.1364 | 0.9732 | 0.9732 |
| 2A early-clean LGBM | 0.9446 | -0.0039 | 0.5003 | 0.1191 | 0.8393 | 0.8393 |
| EBM early-clean | 0.9388 | -0.0093 | 0.5001 | 0.0770 | 0.8272 | 0.8272 |
| 2B Residual xG | 0.9048 | 0.0218 | 0.5032 | 0.1575 | 0.7629 | 0.7625 |
| **2C Dual-Head Skill+Impact** | 0.7866 | **0.5114** | **0.5601** | **0.8984** | 0.7351 | 0.6036 |
| (Skill Head отдельно, test) | 0.5036 | — | — | — | 0.7026 | **0.1276** |

**Поправка Stage 2.6 к диагностике Stage 2.5:** число `player_rank_spearman =
0.0736` у Dual-Head было артефактом бага выравнивания в
`compute_player_rank_spearman` (`df.index.isin(row_index).all()` вместо проверки
вхождения `row_index` в индекс, из-за чего для подвыборки stability брался
`row_pos` и чужие ранги). После исправления тот же Stage 2.5 артефакт даёт
`player_rank_spearman = 0.8950` (role-adjusted `0.8911`, по ролям 0.843–0.954).
Остальные метрики Stage 2.5 (`rank_spearman = 0.5114`, `split_half_r = 0.8984`,
`within_tier_teammate_corr = 0.6036`, Skill Head `0.1276`) не затронуты.

---

## Stage 2.6. Диагностика, AFK-фильтр, ранние timeline-признаки и role Z-score (выполнен)

**Цель:** разобраться в `player_rank_spearman = 0.0736`, убрать AFK-матчи из
train, усилить `Skill Head` без утечек после 15-й минуты и сравнить
Skill/Dual-Head до/после на том же `configs/pinned_eval_ids.json`.

**Артефакты:** `02c_stage2_6_skill_and_diag.py`, `src/timeline_features.py`,
`src/role_features.py`, `reports/stage2_6_summary.json`,
`docs/STAGE2_6_REPORT.md`, `docs/STAGE2_6_FULL_REPORT.md`.

- [x] Диагностика `player_rank_spearman = 0.0736`: 151 стабильных игроков
  распределены по всем 10 тирам и 5 ролям (не сидят в 1–2 тирах); причина —
  баг выравнивания `row_index` vs `row_pos` в `src/evaluator.py`, а не смешение
  ролей. Баг исправлен; добавлены `player_rank_spearman_by_role` и
  `player_rank_spearman_role_adjusted`; отдельно пишутся
  `player_rank_spearman_skill_head` и `player_rank_spearman_dual_head`.
- [x] AFK-фильтр: матчи с `had_afk_teammate == True` хотя бы у одного игрока
  исключаются из train (по `match_id`, включено по умолчанию в Stage 2.6;
  `--include-afk-train` отключает), test/val/stability не меняются.
- [x] В `details["test_no_afk"]` выводятся win/rank/teammate/within-tier метрики
  на чистом срезе test без AFK-матчей.
- [x] Убран `Pandas4Warning` в `update_leaderboard` (строковые fillna через
  `string` dtype).
- [x] Timeline-признаки из `data/timeline_frames.parquet` строго минут `1..15`:
  `cs_at_5`, `cs_at_10`, `xp_at_10`, `xp_diff_at_15` (и `cs/xp_at_15`,
  `cs/xp_diff_at_10`, `xp_at_5`) против оппонента по роли;
  `gold_hoarding_early_15_pct` (минуты 5..15 с `current_gold >= 1300`);
  `roam_entropy_15` / `roam_zone_changes_15` (+ role-scoped SUP/JG версии).
- [x] Role Z-score по train для `cspm`, `vision_per_m`, `wards_cleared_per_m`,
  `dpm`, `deaths_per_30m`, `lane_minions_first_10m` (`src/role_features.py`).
- [x] Один прогон `02c_stage2_6_skill_and_diag.py`: `stage26_skill_baseline` vs
  `stage26_skill_enhanced`, `stage26_dual_head_baseline` vs
  `stage26_dual_head_enhanced`; сравнение `rank_spearman`,
  `player_rank_spearman`, `split_half_r`, `within_tier_teammate_corr`.
- [x] Диагностики внутри-игровой чувствительности и мейн-ролевой стабильности
  (`within_player_win_auc`, `within_player_on_role_win_auc`,
  `within_player_score_std`, `on_role_split_half_r/spearman`,
  `autofill_rate_pct`, `autofill_score_delta`) в
  `details["stability_diagnostics"]` и лидерборде; пересчитаны CPI, Stage 2.5
  (ключевые модели) и Stage 2.6; сводный отчёт —
  `docs/STAGE2_6_FULL_REPORT.md`.
- [x] Синхронизированы `README.md`, `docs/EXPERIMENT_PLAN.md`,
  `docs/ANTI_LEAKAGE_RULES.md`; добавлен smoke-тест CLI
  `--refresh-stability-pin` на синтетическом parquet.

**Ключевые результаты Stage 2.6 (test 1000 матчей / 10 000 строк):**

| Модель | Win AUC | Rank ρ | Adj-Tier AUC | Split-Half r | Within-tier mate corr | Player rank ρ |
|---|---:|---:|---:|---:|---:|---:|
| `stage26_skill_baseline` | — | 0.7215 | 0.6049 | 0.9679 | 0.1308 | 0.9115 |
| **`stage26_skill_enhanced`** | — | **0.7502** | **0.6129** | **0.9722** | **0.1267** | **0.9233** |
| `stage26_dual_head_baseline` | 0.7863 | 0.5132 | 0.5602 | 0.8999 | 0.6062 | 0.8963 |
| **`stage26_dual_head_enhanced`** | **0.7870** | **0.5317** | **0.5624** | **0.9108** | 0.6204 | **0.9103** |

AFK-фильтр train: исключено 853 матча (14 497 → 13 644); в `test_no_afk` (9 440
строк) enhanced Skill `rank_spearman` 0.7455, `within_tier` 0.1156. Подробно —
`docs/STAGE2_6_REPORT.md`.

---

## Stage 3. Sequence / Timeline, нейросети и Student-дистилляция

**Цель:** перейти от табличных признаков к таймлайн-моделям (VAEP / Eval Bar) и
нейросетевым скорерам, затем обучить компактного Student у лучшего учителя.

**Артефакты:** `configs/03_*.yaml`, скрипты `03_*.py`, графики таймлайнов,
Student-модель с `teacher_fidelity_*` в лидерборде.

- [ ] Data pipeline для событий/таймлайна матча (минуты, события, win probability)
- [ ] VAEP / таймлайн-модель; график «Eval Bar вероятности победы по минутам» с аннотацией ключевых событий (`plot_win_probability_timeline`)
- [ ] Нейросетевой скорер (MLP/Transformer) на табличных/последовательных признаках
- [ ] Student-модель: обучение на `teacher_score` (например, CPI или лучший ML-учитель), передача `teacher_scores` в `ValidationHarness`
- [ ] Заполнены `teacher_fidelity_r2` / `teacher_fidelity_spearman` в `leaderboard.csv`
- [ ] Проверка Split-Half на нескольких когортах/окнах и `teammate_corr` для timeline-моделей
- [ ] Обновление `docs/EXPERIMENT_PLAN.md` и `docs/EXPERIMENTS_LOG.md`

**Критерии выхода из Stage 3:**
- [ ] Timeline/нейросетевая модель превосходит табличный baseline (включая Stage 2.6 enhanced Skill Head: `rank_spearman = 0.7502`, `split_half_r = 0.9722`, `player_rank_spearman = 0.9233`) по совокупности `win_roc_auc`, `rank_spearman`, `adjacent_tier_auc`
- [ ] `split_half_r >= 0.7`, `|teammate_corr| <= 0.10`
- [ ] Student достигает `teacher_fidelity_r2 >= 0.7` при сопоставимых или лучших метриках честности

---

## Stage 4. Финальная валидация, упаковка и продакшн

**Цель:** выбрать финальную модель, подтвердить честность на итоговом тесте,
задокументировать и интегрировать в продукт.

**Артефакты:** финальный лидерборд, model card, экспорт весов, интеграция в дашборд.

- [ ] Финальный прогон всех кандидатов на замороженном test-сплите (без изменений после просмотра test)
- [ ] Repeated seeds / bootstrap CI для ключевых метрик; проверка устойчивости ранжирования моделей
- [ ] Model card: назначение, признаки, ограничения, метрики честности, запрещённые сценарии использования
- [ ] Экспорт финальной модели/пайплайна (`model.joblib`, версия фич, config) и smoke-тест инференса
- [ ] Интеграция скора в `lol-match-analytics/dashboard/app.py` (или API) с сохранением CPI как Benchmark #0
- [ ] Мониторинг дрейфа данных и деградации метрик (калибровка, распределение рангов)
- [ ] Финальная запись в `docs/EXPERIMENTS_LOG.md` со ссылкой на отчёт и воспроизводимым run_id

**Критерии выхода из Stage 4:**
- [ ] Все 5 групп метрик финальной модели подтверждены на test и занесены в лидерборд
- [ ] Нет открытых нарушений `ANTI_LEAKAGE_RULES.md`, тесты и пайплайн воспроизводимы одной командой
- [ ] Отчёт и model card готовы к передаче команде/продукту
