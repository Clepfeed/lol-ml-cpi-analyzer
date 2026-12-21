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
| 2026-12-21 13:37 | 20261221_133751_ca4901 | benchmark_0_cpi_heuristic | 00_cpi_benchmark | Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only \| data=player_match.parquet | full | 3182 | 31820 | 500 | 1000 | 34 | 0.7698 | 0.5741 | 0.1954 | 0.1476 | 0.5157 | 0.7157 | 0.7085 | 0.3650 | — | — | [report](../experiments/20261221_133751_ca4901_benchmark_0_cpi_heuristic/report.md) |
| 2026-12-21 13:38 | 20261221_133815_13da1a | baseline_logreg | 01_baseline_logreg_lgbm | Stage 1 baseline: LogisticRegression (C=0.5, class_weight=balanced), auto features minus leaky \| data=player_match.parquet | full | 3182 | 31820 | 500 | 1000 | 34 | 0.9849 | 0.1573 | 0.0461 | 0.0570 | 0.5074 | 0.2020 | 0.1694 | 0.9626 | — | — | [report](../experiments/20261221_133815_13da1a_baseline_logreg/report.md) |
| 2026-12-21 13:41 | 20261221_134135_66962c | baseline_lightgbm | 01_baseline_logreg_lgbm | Stage 1 baseline: LightGBM (600 trees, lr=0.03, num_leaves=31), auto features minus leaky \| data=player_match.parquet | full | 3182 | 31820 | 500 | 1000 | 34 | 0.9854 | 0.1555 | 0.0479 | 0.0325 | 0.5040 | 0.0995 | 0.1040 | 0.9704 | — | — | [report](../experiments/20261221_134135_66962c_baseline_lightgbm/report.md) |
| 2026-12-21 13:45 | 20261221_134541_b346c8 | logreg_snap_4_2k_n500 | scaling_snap_4_2k | Scaling study (500 train matches) \| dataset_tag=snap_4_2k | snap_4_2k | 500 | 5000 | 500 | 1000 | 34 | 0.9816 | 0.1731 | 0.0503 | 0.0409 | 0.5058 | 0.1475 | 0.1294 | 0.9588 | — | — | [report](../experiments/20261221_134541_b346c8_logreg_snap_4_2k_n500/report.md) |
| 2026-12-21 13:46 | 20261221_134611_4ebbdf | lightgbm_snap_4_2k_n500 | scaling_snap_4_2k | Scaling study (500 train matches) \| dataset_tag=snap_4_2k | snap_4_2k | 500 | 5000 | 500 | 1000 | 34 | 0.9725 | 0.2357 | 0.0703 | 0.0345 | 0.5041 | 0.0040 | 0.0328 | 0.9556 | — | — | [report](../experiments/20261221_134611_4ebbdf_lightgbm_snap_4_2k_n500/report.md) |
| 2026-12-21 13:46 | 20261221_134616_23fcad | logreg_snap_4_2k_n1000 | scaling_snap_4_2k | Scaling study (1000 train matches) \| dataset_tag=snap_4_2k | snap_4_2k | 1000 | 10000 | 500 | 1000 | 34 | 0.9838 | 0.1619 | 0.0471 | 0.0538 | 0.5071 | 0.1706 | 0.1074 | 0.9587 | — | — | [report](../experiments/20261221_134616_23fcad_logreg_snap_4_2k_n1000/report.md) |
| 2026-12-21 13:46 | 20261221_134650_066d4e | lightgbm_snap_4_2k_n1000 | scaling_snap_4_2k | Scaling study (1000 train matches) \| dataset_tag=snap_4_2k | snap_4_2k | 1000 | 10000 | 500 | 1000 | 34 | 0.9789 | 0.1916 | 0.0596 | 0.0378 | 0.5045 | 0.0008 | 0.0011 | 0.9623 | — | — | [report](../experiments/20261221_134650_066d4e_lightgbm_snap_4_2k_n1000/report.md) |
| 2026-12-21 13:46 | 20261221_134657_946a1b | logreg_snap_4_2k_all_3182 | scaling_snap_4_2k | Scaling study (all available train) \| dataset_tag=snap_4_2k | snap_4_2k | 3182 | 31820 | 500 | 1000 | 34 | 0.9849 | 0.1573 | 0.0461 | 0.0570 | 0.5074 | 0.1953 | 0.1316 | 0.9626 | — | — | [report](../experiments/20261221_134657_946a1b_logreg_snap_4_2k_all_3182/report.md) |
| 2026-12-21 13:47 | 20261221_134752_4f3a6a | lightgbm_snap_4_2k_all_3182 | scaling_snap_4_2k | Scaling study (all available train) \| dataset_tag=snap_4_2k | snap_4_2k | 3182 | 31820 | 500 | 1000 | 34 | 0.9854 | 0.1555 | 0.0479 | 0.0325 | 0.5040 | 0.0454 | 0.0720 | 0.9704 | — | — | [report](../experiments/20261221_134752_4f3a6a_lightgbm_snap_4_2k_all_3182/report.md) |
| 2026-12-21 13:48 | 20261221_134803_2776f2 | benchmark_0_cpi_heuristic | scaling_snap_4_2k | Scaling study reference Benchmark #0 CPI \| dataset_tag=snap_4_2k | snap_4_2k | 3182 | 31820 | 500 | 1000 | 34 | 0.7698 | 0.5741 | 0.1954 | 0.1476 | 0.5157 | 0.7157 | 0.7085 | 0.3650 | — | — | [report](../experiments/20261221_134803_2776f2_benchmark_0_cpi_heuristic/report.md) |
<!-- EXPERIMENTS_TABLE_END -->
