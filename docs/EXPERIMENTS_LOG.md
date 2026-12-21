# Experiments Log

> Файл обновляется автоматически при каждом запуске через `src/tracker.py`
> (`ExperimentTracker.log_run`). Строки таблицы между маркерами
> `EXPERIMENTS_TABLE_START` / `EXPERIMENTS_TABLE_END` не редактируйте вручную —
> запустите эксперимент (`python run_baseline.py` или свой скрипт с
> `ValidationHarness.run(..., tracker=tracker)`), и строка появится сама.
>
> Каждая строка содержит дату (UTC), `run_id`, модель, эксперимент, заметку,
> основные метрики 5 групп и ссылку на отчёт
> `experiments/{run_id}_{model}/report.md` (конфиг, `metrics.json`, графики,
> артефакты/веса).
>
> ⚠️ Записи с пометкой `SYNTHETIC DEMO` получены на синтетическом
> `data/demo_player_match.parquet` и служат только проверкой пайплайна из
> коробки. Положите реальный `player_match.parquet` в `data/` и перезапустите
> `python run_baseline.py`, чтобы получить настоящие метрики.

<!-- EXPERIMENTS_TABLE_START -->
| Date (UTC) | Run ID | Model | Experiment | Note | Dataset | n_train_m | n_train_rows | n_val_m | n_test_m | n_stab_players | ROC-AUC | LogLoss | Brier | Rank ρ | Adj-Tier AUC | Split-Half r | Split-Half ρ | Teammate corr | Teacher R² | Teacher ρ | Report |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-20 21:26 | 20261220_212619_f464bf | benchmark_0_cpi_heuristic | 00_cpi_benchmark | Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only \| data=demo_player_match.parquet (SYNTHETIC DEMO) — SYNTHETIC DEMO, not real results | — | — | — | — | — | — | 0.7639 | 0.5782 | 0.1976 | 0.7350 | 0.6095 | 0.9643 | 0.9643 | 0.3167 | — | — | [report](../experiments/20261220_212619_f464bf_benchmark_0_cpi_heuristic/report.md) |
| 2026-12-20 21:26 | 20261220_212621_1fd4df | baseline_logreg | 01_baseline_logreg_lgbm | Stage 1 baseline: LogisticRegression (C=0.5, class_weight=balanced), auto features minus leaky \| data=demo_player_match.parquet (SYNTHETIC DEMO) — SYNTHETIC DEMO, not real results | — | — | — | — | — | — | 0.9951 | 0.0836 | 0.0231 | 0.1720 | 0.5130 | 0.0236 | 0.0389 | 0.9414 | — | — | [report](../experiments/20261220_212621_1fd4df_baseline_logreg/report.md) |
| 2026-12-20 21:26 | 20261220_212624_baeed3 | baseline_lightgbm | 01_baseline_logreg_lgbm | Stage 1 baseline: LightGBM (600 trees, lr=0.03, num_leaves=31), auto features minus leaky \| data=demo_player_match.parquet (SYNTHETIC DEMO) — SYNTHETIC DEMO, not real results | — | — | — | — | — | — | 0.9932 | 0.1038 | 0.0300 | 0.1809 | 0.5146 | -0.0056 | 0.0063 | 0.9237 | — | — | [report](../experiments/20261220_212624_baeed3_baseline_lightgbm/report.md) |
<!-- EXPERIMENTS_TABLE_END -->
