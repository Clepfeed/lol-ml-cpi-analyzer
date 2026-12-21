# Отчёт об эксперименте: lightgbm_snap_4_2k_n1000

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261221_134650_066d4e |
| Модель | lightgbm_snap_4_2k_n1000 |
| Тип модели | lightgbm |
| Эксперимент | scaling_snap_4_2k |
| Дата (UTC) | 2026-12-21T13:46:50Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_4_2k |
| n_train_matches | 1000 |
| n_train_rows | 10000 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 34 |
| Заметка | Scaling study (1000 train matches) \| dataset_tag=snap_4_2k |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9789 |
|  | Win LogLoss | `win_logloss` | 0.1916 |
|  | Win Brier | `win_brier` | 0.0596 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.0378 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5045 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.0008 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.0011 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.9623 |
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
      "1v2": 0.506305,
      "2v3": 0.5006099999999999,
      "3v4": 0.50891,
      "4v5": 0.4988849999999999,
      "5v6": 0.511585,
      "6v7": 0.5080500000000001,
      "7v8": 0.5057349999999999,
      "8v9": 0.496425,
      "9v10": 0.5035999999999999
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
      "TOP": 0.05231823470432798,
      "JUNGLE": 0.04347288276276728,
      "MID": 0.029830177340282888,
      "BOTTOM": 0.009699949386923548,
      "SUPPORT": 0.05370102324348922
    }
  },
  "stability_out_of_sample_check": {
    "checked": true,
    "n_train_match_ids": 1000,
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
  "model_family": "lightgbm",
  "dataset_tag": "snap_4_2k",
  "n_train_matches": 1000,
  "n_train_rows": 10000,
  "n_val_matches": 500,
  "n_test_matches": 1000,
  "n_features": 84,
  "step_label": "1000 train matches"
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "scaling_snap_4_2k",
  "model_name": "lightgbm_snap_4_2k_n1000",
  "model_type": "lightgbm",
  "features": {
    "target": "win",
    "mode": "auto",
    "include": null,
    "categorical": [
      "position",
      "champion"
    ],
    "extra_exclude": [],
    "scale_numeric": false,
    "one_hot_min_frequency": 30
  },
  "model": {
    "n_estimators": 600,
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 40,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "random_state": 42,
    "verbose": -1
  },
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
      "n_train_matches": 1000,
      "n_val_matches": 500,
      "n_test_matches": 1000,
      "n_stability_matches": 848,
      "n_stability_players": 34,
      "n_train_rows": 10000,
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
      "max_train_matches": 1000,
      "n_train_requested_matches": 1000,
      "n_train_selected_matches": 1000,
      "train_subsample_applied": true,
      "train_subsample_skipped": false,
      "train_subsample_reason": null,
      "n_train": 10000,
      "n_val": 5000,
      "n_test": 10000,
      "n_stability": 8480
    }
  },
  "stability": {
    "min_matches": 25,
    "cohort_col": "cohort",
    "cohort_value": "stability",
    "time_col": "game_start_timestamp",
    "player_col": "player_id",
    "match_col": "match_id",
    "oof_n_splits": 5,
    "prediction_source": "out_of_sample_pinned_stability",
    "pinned_matches": 848
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Stage 1 baseline: LightGBM (600 trees, lr=0.03, num_leaves=31), auto features minus leaky",
  "dataset_tag": "snap_4_2k",
  "data": {
    "source": "player_match.parquet",
    "path": "E:\\Code\\Portfolio\\lol-ml-cpi-analyzer\\data\\player_match.parquet",
    "rows": 55300,
    "matches": 5530
  },
  "scaling": {
    "dataset_tag": "snap_4_2k",
    "n_train_matches": 1000,
    "max_train_matches": 1000,
    "train_subsample_applied": true,
    "n_features": 84
  }
}
```
