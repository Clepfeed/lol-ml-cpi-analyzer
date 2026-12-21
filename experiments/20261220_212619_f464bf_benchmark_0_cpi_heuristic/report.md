# Отчёт об эксперименте: benchmark_0_cpi_heuristic

> ⚠️ **Данные синтетические (demo).** Положите реальный `player_match.parquet` в `data/` и перезапустите пайплайн, чтобы получить настоящие метрики.

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261220_212619_f464bf |
| Модель | benchmark_0_cpi_heuristic |
| Тип модели | heuristic_benchmark |
| Эксперимент | 00_cpi_benchmark |
| Дата (UTC) | 2026-12-20T21:26:19Z |
| Источник данных | demo_player_match.parquet (SYNTHETIC DEMO) |
| Заметка | Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only \| data=demo_player_match.parquet (SYNTHETIC DEMO) — SYNTHETIC DEMO, not real results |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.7639 |
|  | Win LogLoss | `win_logloss` | 0.5782 |
|  | Win Brier | `win_brier` | 0.1976 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.7350 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.6095 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.9643 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.9643 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.3167 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### benchmark_0_cpi_heuristic_score_distribution

![benchmark_0_cpi_heuristic_score_distribution](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_score_distribution.png)

Файл: [benchmark_0_cpi_heuristic_score_distribution.png](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_score_distribution.png)

### benchmark_0_cpi_heuristic_calibration

![benchmark_0_cpi_heuristic_calibration](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_calibration.png)

Файл: [benchmark_0_cpi_heuristic_calibration.png](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_calibration.png)

### benchmark_0_cpi_heuristic_split_half

![benchmark_0_cpi_heuristic_split_half](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_split_half.png)

Файл: [benchmark_0_cpi_heuristic_split_half.png](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_split_half.png)

### timeline_template

![timeline_template](../../reports/figures/00_cpi_benchmark/timeline_template.png)

Файл: [timeline_template.png](../../reports/figures/00_cpi_benchmark/timeline_template.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `cpi_scores_all.parquet`: [artifacts/cpi_scores_all.parquet](artifacts/cpi_scores_all.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- `calibration.json`: [artifacts/calibration.json](artifacts/calibration.json)
- Конфиг: [config.json](config.json)
- Метрики: [metrics.json](metrics.json)
- Ссылки на графики: [figures.json](figures.json)

## Детали оценки

```json
{
  "n_eval": 2200,
  "eval_seed": 42,
  "win_reason": null,
  "rank": {
    "rank_level": "player",
    "n_rank_rows": 2200,
    "n_rank_players": 817,
    "adjacent_tier_pairs": {
      "1v2": 0.6475462962962963,
      "2v3": 0.5590621319199058,
      "3v4": 0.6375472512120962,
      "4v5": 0.5987562231466957,
      "5v6": 0.6123400541862423,
      "6v7": 0.6364815979867883,
      "7v8": 0.6015295358649789,
      "8v9": 0.6265822784810127,
      "9v10": 0.5656199677938809
    },
    "tier_counts": {
      "Iron": 135,
      "Bronze": 240,
      "Silver": 283,
      "Gold": 344,
      "Platinum": 341,
      "Emerald": 289,
      "Diamond": 264,
      "Master": 158,
      "Grandmaster": 92,
      "Challenger": 54
    }
  },
  "stability": {
    "n_players": 140,
    "n_rows": 4224
  },
  "stability_summary": {
    "n_players": 140,
    "n_rows": 4224,
    "n_even": 2148,
    "n_odd": 2076,
    "min_matches": 25,
    "min_games_per_player": 26,
    "max_games_per_player": 35
  },
  "stability_reason": null,
  "teammate": {
    "n_pairs": 2200,
    "n_teammates": 4
  },
  "fidelity_reason": "no_teacher_scores",
  "cpi_valid_rows": 11000,
  "cpi_nan_rows": 0,
  "calibration": {
    "method": "platt_logistic_regression",
    "C": 1.0,
    "fitted_on": "train",
    "fitted": true,
    "coef": 0.0842593532728781,
    "intercept": -4.946548358232653,
    "n_train_rows": 6600
  },
  "model_family": "heuristic_cpi_v2"
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "00_cpi_benchmark",
  "model_name": "benchmark_0_cpi_heuristic",
  "model_type": "heuristic_benchmark",
  "split": {
    "group_col": "match_id",
    "target_col": "win",
    "test_size": 0.2,
    "val_size": 0.25,
    "seed": 42,
    "stratify": true,
    "rank_col": "player_rank",
    "summary": {
      "seed": 42,
      "group_col": "match_id",
      "test_size": 0.2,
      "val_size": 0.25,
      "stratify": true,
      "n_val_folds": 4,
      "method": "stratified_group_kfold",
      "n_rows": 11000,
      "n_groups": 1100,
      "n_train_groups": 660,
      "n_val_groups": 220,
      "n_test_groups": 220,
      "n_train": 6600,
      "n_val": 2200,
      "n_test": 2200
    }
  },
  "calibration": {
    "method": "platt",
    "C": 1.0,
    "fitted": {
      "method": "platt_logistic_regression",
      "C": 1.0,
      "fitted_on": "train",
      "fitted": true,
      "coef": 0.0842593532728781,
      "intercept": -4.946548358232653,
      "n_train_rows": 6600
    }
  },
  "stability": {
    "min_matches": 25,
    "cohort_col": "cohort",
    "cohort_value": "stability",
    "time_col": "game_start_timestamp",
    "player_col": "player_id",
    "match_col": "match_id"
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only",
  "data": {
    "source": "demo_player_match.parquet (SYNTHETIC DEMO)",
    "path": "E:\\Code\\Python\\LoL\\Datataker_dashboard\\ml_lab\\data\\demo_player_match.parquet",
    "rows": 11000,
    "matches": 1100,
    "is_demo": true
  }
}
```
