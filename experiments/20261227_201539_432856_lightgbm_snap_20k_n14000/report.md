# Отчёт об эксперименте: lightgbm_snap_20k_n14000

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_201539_432856 |
| Модель | lightgbm_snap_20k_n14000 |
| Тип модели | lightgbm |
| Эксперимент | scaling_snap_20k |
| Дата (UTC) | 2026-12-27T20:15:39Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14000 |
| n_train_rows | 140000 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Scaling study (14000 train matches) \| dataset_tag=snap_20k |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9901 |
|  | Win LogLoss | `win_logloss` | 0.1329 |
|  | Win Brier | `win_brier` | 0.0398 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.0238 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5030 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.1361 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1906 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.9730 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.9730 |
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
      "1v2": 0.50322,
      "2v3": 0.50152,
      "3v4": 0.5070650000000001,
      "4v5": 0.50171,
      "5v6": 0.50514,
      "6v7": 0.49763999999999997,
      "7v8": 0.5126850000000001,
      "8v9": 0.49503,
      "9v10": 0.5034050000000001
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
      "TOP": 0.03466888802519892,
      "JUNGLE": 0.03146685606472788,
      "MID": 0.015370798523125107,
      "BOTTOM": -0.0061306088935433,
      "SUPPORT": 0.043543965286297205
    }
  },
  "stability_out_of_sample_check": {
    "checked": true,
    "n_train_match_ids": 14000,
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
  "player_rank_spearman": -0.03946356233147521,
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
  "model_family": "lightgbm",
  "dataset_tag": "snap_20k",
  "n_train_matches": 14000,
  "n_train_rows": 140000,
  "n_val_matches": 500,
  "n_test_matches": 1000,
  "n_features": 138,
  "step_label": "14000 train matches"
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "scaling_snap_20k",
  "model_name": "lightgbm_snap_20k_n14000",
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
      "stratified_matches": 15997,
      "stability_ready": true,
      "stability_players_available": 151,
      "pinned_created": false,
      "pinned_updated": false,
      "stability_filled_now": false,
      "stability_refreshed_now": false,
      "stability_cohort_matches_total": 4000,
      "n_excluded_stability_matches": 592,
      "n_train_matches": 14000,
      "n_val_matches": 500,
      "n_test_matches": 1000,
      "n_stability_matches": 3408,
      "n_stability_players": 151,
      "n_train_rows": 140000,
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
      "max_train_matches": 14000,
      "n_train_requested_matches": 14000,
      "n_train_selected_matches": 14000,
      "train_subsample_applied": true,
      "train_subsample_skipped": false,
      "train_subsample_reason": null,
      "n_train": 140000,
      "n_val": 5000,
      "n_test": 10000,
      "n_stability": 34080,
      "n_stability_excluded": 5920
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
    "pinned_matches": 3408
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Stage 1 baseline: LightGBM (600 trees, lr=0.03, num_leaves=31), auto features minus leaky",
  "dataset_tag": "snap_20k",
  "data": {
    "source": "player_match.parquet",
    "path": "E:\\Code\\Portfolio\\lol-ml-cpi-analyzer\\data\\player_match.parquet",
    "rows": 199970,
    "matches": 19997
  },
  "scaling": {
    "dataset_tag": "snap_20k",
    "n_train_matches": 14000,
    "max_train_matches": 14000,
    "train_subsample_applied": true,
    "n_features": 138
  }
}
```
