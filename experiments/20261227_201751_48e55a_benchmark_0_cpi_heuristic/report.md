# Отчёт об эксперименте: benchmark_0_cpi_heuristic

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_201751_48e55a |
| Модель | benchmark_0_cpi_heuristic |
| Тип модели | heuristic_benchmark |
| Эксперимент | scaling_snap_20k |
| Дата (UTC) | 2026-12-27T20:17:51Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14497 |
| n_train_rows | 144970 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Scaling study reference Benchmark #0 CPI \| dataset_tag=snap_20k |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.7698 |
|  | Win LogLoss | `win_logloss` | 0.5742 |
|  | Win Brier | `win_brier` | 0.1954 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.1476 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5157 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.5714 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.5636 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.3650 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.3419 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

_Графики для этого запуска не сгенерированы._

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- Конфиг: [config.json](config.json)
- Метрики: [metrics.json](metrics.json)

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
    "n_train_match_ids": 14497,
    "n_stability_match_ids": 3408,
    "n_overlap": 0,
    "ok": true
  },
  "n_stability_players": 151,
  "stability": {
    "n_players": 151,
    "n_rows": 4259,
    "n_rows_expected": 4259,
    "n_rows_missing_index": 0,
    "score_coverage": 1.0
  },
  "stability_summary": {
    "n_players": 151,
    "n_rows": 4259,
    "n_even": 2162,
    "n_odd": 2097,
    "min_matches": 20,
    "min_games_per_player": 20,
    "max_games_per_player": 38
  },
  "stability_reason": null,
  "player_rank_spearman": 0.07219577687867088,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null
  },
  "teammate": {
    "n_pairs": 10000,
    "n_teammates": 4,
    "within_tier": {
      "n_pairs": 10000,
      "n_teammates": 4,
      "n_tiers": 10,
      "method": "demean_score_by_tier_then_teammate_corr",
      "tier_col": "tier_label"
    }
  },
  "fidelity_reason": "no_teacher_scores",
  "model_family": "cpi",
  "dataset_tag": "snap_20k",
  "n_train_matches": 14497,
  "n_train_rows": 144970,
  "n_val_matches": 500,
  "n_test_matches": 1000
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "scaling_snap_20k",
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
      "stratified_matches": 15997,
      "stability_ready": true,
      "stability_players_available": 151,
      "pinned_created": false,
      "pinned_updated": false,
      "stability_filled_now": false,
      "stability_refreshed_now": false,
      "stability_cohort_matches_total": 4000,
      "n_excluded_stability_matches": 592,
      "n_train_matches": 14497,
      "n_val_matches": 500,
      "n_test_matches": 1000,
      "n_stability_matches": 3408,
      "n_stability_players": 151,
      "n_train_rows": 144970,
      "n_val_rows": 5000,
      "n_test_rows": 10000,
      "n_stability_rows": 34080,
      "n_stability_excluded_rows": 5920,
      "tier_col": "tier_label",
      "targets": {
        "test_matches": 1000,
        "val_matches": 500,
        "min_train_matches": 300
      },
      "n_train_available_matches": 14497,
      "max_train_matches": null,
      "n_train_selected_matches": 14497,
      "train_subsample_applied": false,
      "train_subsample_skipped": false,
      "train_subsample_reason": null,
      "n_train": 144970,
      "n_val": 5000,
      "n_test": 10000,
      "n_stability": 34080,
      "n_stability_excluded": 5920
    }
  },
  "calibration": {
    "method": "platt",
    "C": 1.0
  },
  "stability": {
    "min_matches": 25,
    "cohort_col": "cohort",
    "cohort_value": "stability",
    "time_col": "game_start_timestamp",
    "player_col": "player_id",
    "match_col": "match_id",
    "prediction_source": "deterministic_heuristic_full_cohort",
    "pinned_matches": 3408
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only",
  "dataset_tag": "snap_20k",
  "data": {
    "source": "player_match.parquet",
    "path": "E:\\Code\\Portfolio\\lol-ml-cpi-analyzer\\data\\player_match.parquet",
    "rows": 199970,
    "matches": 19997
  }
}
```
