# Отчёт об эксперименте: benchmark_0_cpi_heuristic

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261221_133751_ca4901 |
| Модель | benchmark_0_cpi_heuristic |
| Тип модели | heuristic_benchmark |
| Эксперимент | 00_cpi_benchmark |
| Дата (UTC) | 2026-12-21T13:37:51Z |
| Источник данных | player_match.parquet |
| Dataset tag | full |
| n_train_matches | 3182 |
| n_train_rows | 31820 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 34 |
| Заметка | Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.7698 |
|  | Win LogLoss | `win_logloss` | 0.5741 |
|  | Win Brier | `win_brier` | 0.1954 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.1476 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5157 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.7157 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.7085 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.3650 |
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
  "n_eval": 10000,
  "eval_seed": 42,
  "win_reason": null,
  "rank": {
    "rank_level": "player_role",
    "n_rank_rows": 10000,
    "n_rank_players": 8084,
    "adjacent_tier_pairs": {
      "1v2": 0.523615,
      "2v3": 0.5142775,
      "3v4": 0.5075125,
      "4v5": 0.5374825,
      "5v6": 0.5042825,
      "6v7": 0.5204125,
      "7v8": 0.5070224999999999,
      "8v9": 0.5300175,
      "9v10": 0.4967325000000001
    },
    "tier_counts": {
      "Iron": 1000,
      "Bronze": 1000,
      "Silver": 1000,
      "Gold": 1000,
      "Platinum": 1000,
      "Emerald": 1000,
      "Diamond": 1000,
      "Master": 1000,
      "Grandmaster": 1000,
      "Challenger": 1000
    },
    "role_stratified": true,
    "roles_used": [
      "BOTTOM",
      "JUNGLE",
      "MID",
      "SUPPORT",
      "TOP"
    ],
    "rank_spearman_by_role": {
      "TOP": 0.07253121550994503,
      "JUNGLE": 0.1694103598395658,
      "MID": 0.14280633006805304,
      "BOTTOM": 0.13161456756152418,
      "SUPPORT": 0.2216457597420033
    }
  },
  "stability_out_of_sample_check": {
    "checked": true,
    "n_train_match_ids": 3182,
    "n_stability_match_ids": 848,
    "n_overlap": 0,
    "ok": true
  },
  "n_stability_players": 34,
  "stability": {
    "n_players": 34,
    "n_rows": 956,
    "n_rows_expected": 956,
    "n_rows_missing_index": 0,
    "score_coverage": 1.0
  },
  "stability_summary": {
    "n_players": 34,
    "n_rows": 956,
    "n_even": 484,
    "n_odd": 472,
    "min_matches": 20,
    "min_games_per_player": 20,
    "max_games_per_player": 32
  },
  "stability_reason": null,
  "teammate": {
    "n_pairs": 10000,
    "n_teammates": 4
  },
  "fidelity_reason": "no_teacher_scores",
  "cpi_valid_rows": 55300,
  "cpi_nan_rows": 0,
  "calibration": {
    "method": "platt_logistic_regression",
    "C": 1.0,
    "fitted_on": "train",
    "fitted": true,
    "coef": 0.06961617425330385,
    "intercept": -3.554683095182963,
    "n_train_rows": 31820
  },
  "model_family": "heuristic_cpi_v2",
  "stability_prediction_source": "deterministic_heuristic_full_cohort"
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
      "method": "pinned_eval_set",
      "seed": 42,
      "group_col": "match_id",
      "pinned_path": "E:\\Code\\Portfolio\\lol-ml-cpi-analyzer\\configs\\pinned_eval_ids.json",
      "stratified_matches": 4424,
      "stability_ready": true,
      "stability_players_available": 34,
      "pinned_created": false,
      "pinned_updated": false,
      "stability_filled_now": false,
      "n_train_matches": 3182,
      "n_val_matches": 500,
      "n_test_matches": 1000,
      "n_stability_matches": 848,
      "n_stability_players": 34,
      "n_train_rows": 31820,
      "n_val_rows": 5000,
      "n_test_rows": 10000,
      "n_stability_rows": 8480,
      "tier_col": "tier_label",
      "targets": {
        "test_matches": 1000,
        "val_matches": 500,
        "min_train_matches": 300
      },
      "n_train_available_matches": 3182,
      "max_train_matches": null,
      "n_train_selected_matches": 3182,
      "train_subsample_applied": false,
      "train_subsample_skipped": false,
      "train_subsample_reason": null,
      "n_train": 31820,
      "n_val": 5000,
      "n_test": 10000,
      "n_stability": 8480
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
      "coef": 0.06961617425330385,
      "intercept": -3.554683095182963,
      "n_train_rows": 31820
    }
  },
  "stability": {
    "min_matches": 20,
    "cohort_col": "cohort",
    "cohort_value": "stability",
    "time_col": "game_start_timestamp",
    "player_col": "player_id",
    "match_col": "match_id",
    "prediction_source": "deterministic_heuristic_full_cohort",
    "pinned_matches": 848
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only",
  "data": {
    "source": "player_match.parquet",
    "path": "E:\\Code\\Portfolio\\lol-ml-cpi-analyzer\\data\\player_match.parquet",
    "rows": 55300,
    "matches": 5530,
    "is_demo": false
  }
}
```
