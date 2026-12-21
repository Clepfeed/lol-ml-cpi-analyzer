# План ML-экспериментов: Stage 1 → Stage 4

> **Цель лаборатории:** честно оценивать индивидуальное мастерство игрока
> League of Legends **без Ground Truth** — по предсказанию победы, различению
> рангов, стабильности и независимости от тиммейтов.
>
> **Единый бенчмарк:** `src/evaluator.py` → `reports/leaderboard.csv` +
> `reports/figures/{experiment}/…` + `experiments/{run_id}_{model}/…` +
> `docs/EXPERIMENTS_LOG.md`.
>
> **Текущий статус:** Stage 1 выполнен на первом реальном снапшоте (5 530 матчей,
> `data/player_match.parquet`, 21.12.2026): CPI / LogReg / LightGBM прогнаны на
> замороженном Pinned Eval Set (`configs/pinned_eval_ids.json`), scaling study —
> шаги 500/1000/3182. Итоги и Sanity Check (флаг утечки финальных статов,
> `win_roc_auc` ML ≈ 0.985, `teammate_corr` ≈ 0.96–0.97) —
> в `docs/STAGE1_REAL_BASELINE_REPORT.md`. Синтетический demo
> (`data/demo_player_match.parquet`) остаётся отдельно как smoke-датасет.

Легенда: `[x]` — готово, `[ ]` — запланировано / ждёт реальных данных.

---

## Stage 0. Инфраструктура ML-воркспейса (фундамент)

- [x] Структура репозитория `lol-ml-cpi-analyzer`: `configs/`, `src/`, `data/`, `reports/figures/`, `experiments/`, `docs/`, `notebooks/`, `tests/`
- [x] YAML-конфиги экспериментов: признаки, сплиты, гиперпараметры (`configs/*.yaml`)
- [x] `src/splits.py`: строгий `GroupShuffleSplit` (test) + `StratifiedGroupKFold` (train/val) по `match_id`, `make_group_kfold`, `assert_group_disjoint`, `make_stability_eval` (чётные/нечётные игры, `>=25` матчей, когорта `stability`)
- [x] `src/features.py`: анти-лизинговый список колонок, авто-выбор признаков, `ColumnTransformer` (median impute, scaling, OneHot), извлечение важности признаков
- [x] `src/evaluator.py`: Validation Harness для любой модели — 5 групп метрик, `reports/leaderboard.csv`, `ValidationHarness.run`
- [x] `src/stability.py`: строгие match-grouped out-of-fold предсказания для честной Split-Half Stability (`compute_oof_predictions`)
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

**Артефакты:** новые конфиги `configs/02_*.yaml`, скрипты `02_*.py`, обновлённый
лидерборд и SHAP/EBM-графики.

- [ ] Роле-специфичные и командно-относительные признаки (доли от среднего по роли, перцентили внутри матча, diff к оппоненту по позиции) — только из текущего матча
- [ ] Causal-история игрока (rolling-признаки строго по прошлым матчам до текущего `game_start_timestamp`) с отдельным аудитом анти-лизинга
- [ ] `CatBoost` / `XGBoost` / tuned `LightGBM` (Optuna) — сравнение на одном сплите
- [ ] `ExplainableBoostingClassifier` (EBM) и SHAP-анализ; график топ-20 признаков для каждой интерпретируемой модели
- [ ] Калибровка вероятностей (isotonic/Platt на val) и проверка `win_brier` / `win_logloss`
- [ ] Модель ранжирования (pairwise/LambdaRank) или многозадачная голова `win + rank`
- [ ] Аудит анти-лизинга: ревью `resolved_columns`, `teammate_corr`, `split_half_r`
- [ ] Повторные seed-прогоны и доверительные интервалы метрик

**Критерии выхода из Stage 2:**
- [ ] `win_roc_auc` и `adjacent_tier_auc` лучше baseline из Stage 1 на реальных данных
- [ ] `|teammate_corr|` не вырос существенно относительно CPI (цель: `<= 0.15`, лучше ближе к 0)
- [ ] `split_half_r >= 0.6` (для стабильных моделей) и метрики воспроизводимы при смене seed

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
- [ ] Timeline/нейросетевая модель превосходит табличный baseline по совокупности `win_roc_auc`, `rank_spearman`, `adjacent_tier_auc`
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
