# Отчёт об эксперименте: stage2_residual_deconfounded

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261221_151436_1b92f4 |
| Модель | stage2_residual_deconfounded |
| Тип модели | lightgbm |
| Эксперимент | 02_stage2_clean_and_skill |
| Дата (UTC) | 2026-12-21T15:14:36Z |
| Источник данных | player_match.parquet |
| Dataset tag | full |
| n_train_matches | 3182 |
| n_train_rows | 31820 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 34 |
| Заметка | Stage 2B residual-xG deconfounded: stats residualised OOF vs allies_gd15/allies_kills_15/duration/position \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9313 |
|  | Win LogLoss | `win_logloss` | 0.3349 |
|  | Win Brier | `win_brier` | 0.1042 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.0093 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5020 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.1721 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1801 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.8555 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage2_residual_deconfounded_score_distribution

![stage2_residual_deconfounded_score_distribution](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_score_distribution.png)

Файл: [stage2_residual_deconfounded_score_distribution.png](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_score_distribution.png)

### stage2_residual_deconfounded_calibration

![stage2_residual_deconfounded_calibration](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_calibration.png)

Файл: [stage2_residual_deconfounded_calibration.png](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_calibration.png)

### stage2_residual_deconfounded_split_half

![stage2_residual_deconfounded_split_half](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_split_half.png)

Файл: [stage2_residual_deconfounded_split_half.png](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_split_half.png)

### stage2_residual_deconfounded_top20_features

![stage2_residual_deconfounded_top20_features](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_top20_features.png)

Файл: [stage2_residual_deconfounded_top20_features.png](../../reports/figures/02_stage2_clean_and_skill/stage2_residual_deconfounded_top20_features.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `residualization_summary.csv`: [artifacts/residualization_summary.csv](artifacts/residualization_summary.csv)
- `residualization_oof_residuals_train.parquet`: [artifacts/residualization_oof_residuals_train.parquet](artifacts/residualization_oof_residuals_train.parquet)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- `stability_oof_predictions.parquet`: [artifacts/stability_oof_predictions.parquet](artifacts/stability_oof_predictions.parquet)
- `feature_importance.csv`: [artifacts/feature_importance.csv](artifacts/feature_importance.csv)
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
      "1v2": 0.49792500000000006,
      "2v3": 0.50884,
      "3v4": 0.48612,
      "4v5": 0.5034600000000001,
      "5v6": 0.5079750000000001,
      "6v7": 0.505535,
      "7v8": 0.49201500000000004,
      "8v9": 0.5185150000000001,
      "9v10": 0.497715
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
      "TOP": -0.005109281517662154,
      "JUNGLE": 0.022598759160227817,
      "MID": 0.0035484323606562486,
      "BOTTOM": -0.007936404566039761,
      "SUPPORT": 0.03346661882579825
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
  "stage": "2B_residual_deconfounded",
  "n_features": 35,
  "residual_targets": [
    "dpm",
    "dgr",
    "cspm",
    "kill_participation_pct",
    "deaths_per_30m",
    "gold_diff_at_15",
    "plates_diff"
  ],
  "confounders_used_only_for_residualization": [
    "position",
    "allies_gd15",
    "allies_kills_15",
    "duration_seconds"
  ],
  "residualizer_oof_splits": 5,
  "residualizer_group_col": "match_id",
  "residualization_oof_r2": {
    "dpm": 0.33611290415785633,
    "dgr": 0.27925674942488066,
    "cspm": 0.7703644455948284,
    "kill_participation_pct": 0.24930584327818073,
    "deaths_per_30m": 0.1735953701461065,
    "gold_diff_at_15": 0.09128182106369354,
    "plates_diff": 0.18545731873056037
  },
  "stability_prediction_source": "out_of_fold_group_kfold",
  "stability_oof_splits": 5
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "02_stage2_clean_and_skill",
  "model_name": "stage2_residual_deconfounded",
  "model_type": "lightgbm",
  "feature_mode": "clean_individual + OOF residual deconfounding",
  "residualizer": {
    "target_columns": [
      "dpm",
      "dgr",
      "cspm",
      "kill_participation_pct",
      "deaths_per_30m",
      "gold_diff_at_15",
      "plates_diff"
    ],
    "confounders": [
      "position",
      "allies_gd15",
      "allies_kills_15",
      "duration_seconds"
    ],
    "n_splits": 5,
    "group_col": "match_id",
    "oof_on_train_then_fold_average_predict_val_test": true
  },
  "features": {
    "resolved_columns": [
      "resid_cspm",
      "resid_dpm",
      "turret_dpm",
      "resid_dgr",
      "vision_per_m",
      "wards_placed_per_m",
      "wards_cleared_per_m",
      "control_wards_per_m",
      "cc_per_m",
      "mitigated_per_m",
      "resid_kill_participation_pct",
      "resid_deaths_per_30m",
      "deaths_before_obj_per_30m",
      "isolated_deaths_per_30m",
      "solo_deaths_per_30m",
      "never_died",
      "first_death_sec_filled",
      "gold_unspent_at_death_avg",
      "bounties_given",
      "bounties_collected",
      "team_bounties_presence_pct",
      "has_team_bounties",
      "deaths_by_enemy_jungler_at_15",
      "resid_gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "kills_at_15",
      "deaths_at_15",
      "assists_at_15",
      "opp_kills_on_me_at_15",
      "opp_kills_on_teammates_at_15",
      "level_6_seconds",
      "item_1_time_diff_vs_opp_sec",
      "resid_plates_diff",
      "position"
    ],
    "resolved_numeric": [
      "resid_cspm",
      "resid_dpm",
      "turret_dpm",
      "resid_dgr",
      "vision_per_m",
      "wards_placed_per_m",
      "wards_cleared_per_m",
      "control_wards_per_m",
      "cc_per_m",
      "mitigated_per_m",
      "resid_kill_participation_pct",
      "resid_deaths_per_30m",
      "deaths_before_obj_per_30m",
      "isolated_deaths_per_30m",
      "solo_deaths_per_30m",
      "never_died",
      "first_death_sec_filled",
      "gold_unspent_at_death_avg",
      "bounties_given",
      "bounties_collected",
      "team_bounties_presence_pct",
      "has_team_bounties",
      "deaths_by_enemy_jungler_at_15",
      "resid_gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "kills_at_15",
      "deaths_at_15",
      "assists_at_15",
      "opp_kills_on_me_at_15",
      "opp_kills_on_teammates_at_15",
      "level_6_seconds",
      "item_1_time_diff_vs_opp_sec",
      "resid_plates_diff"
    ],
    "resolved_categorical": [
      "position"
    ]
  },
  "model": {
    "kind": "lightgbm",
    "random_state": 42,
    "n_estimators": 400
  },
  "split": {
    "method": "pinned_eval_set",
    "seed": 42,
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
  "stability": {
    "prediction_source": "out_of_fold_group_kfold",
    "oof_n_splits": 5,
    "min_matches": 20
  }
}
```
