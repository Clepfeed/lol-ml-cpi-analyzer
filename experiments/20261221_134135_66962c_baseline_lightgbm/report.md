# Отчёт об эксперименте: baseline_lightgbm

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261221_134135_66962c |
| Модель | baseline_lightgbm |
| Тип модели | lightgbm |
| Эксперимент | 01_baseline_logreg_lgbm |
| Дата (UTC) | 2026-12-21T13:41:35Z |
| Источник данных | player_match.parquet |
| Dataset tag | full |
| n_train_matches | 3182 |
| n_train_rows | 31820 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 34 |
| Заметка | Stage 1 baseline: LightGBM (600 trees, lr=0.03, num_leaves=31), auto features minus leaky \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9854 |
|  | Win LogLoss | `win_logloss` | 0.1555 |
|  | Win Brier | `win_brier` | 0.0479 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.0325 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5040 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.0995 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1040 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.9704 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### baseline_lightgbm_score_distribution

![baseline_lightgbm_score_distribution](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_score_distribution.png)

Файл: [baseline_lightgbm_score_distribution.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_score_distribution.png)

### baseline_lightgbm_calibration

![baseline_lightgbm_calibration](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_calibration.png)

Файл: [baseline_lightgbm_calibration.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_calibration.png)

### baseline_lightgbm_split_half

![baseline_lightgbm_split_half](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_split_half.png)

Файл: [baseline_lightgbm_split_half.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_split_half.png)

### baseline_lightgbm_top20_features

![baseline_lightgbm_top20_features](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_top20_features.png)

Файл: [baseline_lightgbm_top20_features.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_lightgbm_top20_features.png)

### timeline_template

![timeline_template](../../reports/figures/01_baseline_logreg_lgbm/timeline_template.png)

Файл: [timeline_template.png](../../reports/figures/01_baseline_logreg_lgbm/timeline_template.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- `validation_metrics.json`: [artifacts/validation_metrics.json](artifacts/validation_metrics.json)
- `feature_importance.csv`: [artifacts/feature_importance.csv](artifacts/feature_importance.csv)
- `stability_oof_predictions.parquet`: [artifacts/stability_oof_predictions.parquet](artifacts/stability_oof_predictions.parquet)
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
      "1v2": 0.5070399999999999,
      "2v3": 0.50047,
      "3v4": 0.511325,
      "4v5": 0.49683,
      "5v6": 0.5084950000000001,
      "6v7": 0.503345,
      "7v8": 0.5108500000000001,
      "8v9": 0.49715499999999996,
      "9v10": 0.500675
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
      "TOP": 0.04908515203306512,
      "JUNGLE": 0.03342766638537705,
      "MID": 0.02711422495520034,
      "BOTTOM": 0.0022546986518224114,
      "SUPPORT": 0.050851987401009484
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
  "model_family": "lightgbm",
  "n_features": 84,
  "n_numeric_features": 82,
  "n_categorical_features": 2,
  "train_roc_auc": 0.9996356508819052,
  "val_roc_auc": 0.98660624,
  "stability_prediction_source": "out_of_fold_group_kfold",
  "stability_oof_splits": 5
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "01_baseline_logreg_lgbm",
  "model_name": "baseline_lightgbm",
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
    "one_hot_min_frequency": 30,
    "resolved_columns": [
      "position",
      "champion",
      "queue_id",
      "duration_seconds",
      "kills",
      "deaths",
      "assists",
      "kda",
      "kill_participation_pct",
      "first_death_seconds",
      "deaths_before_objective_60s",
      "isolated_deaths",
      "solo_deaths",
      "solo_kills",
      "first_blood_kill",
      "first_blood_assist",
      "first_blood_victim",
      "deaths_by_enemy_jungler_at_15",
      "gold_unspent_at_death_avg",
      "bounties_collected",
      "bounties_given",
      "team_kill_bounties_total",
      "teammates_bounties_total",
      "teammates_bounties_with_me",
      "teammates_bounties_without_me",
      "team_bounties_with_me",
      "team_bounties_without_me",
      "team_bounties_presence_pct",
      "team_kill_bounties_count",
      "teammates_bounties_with_me_count",
      "teammates_bounties_without_me_count",
      "team_objective_bounties_total",
      "team_bounties_total",
      "turret_plates_taken",
      "opp_turret_plates_taken",
      "first_tower_kill",
      "first_tower_assist",
      "damage_to_turrets",
      "damage_to_champions",
      "damage_taken",
      "team_damage_pct",
      "damage_taken_pct",
      "damage_self_mitigated",
      "total_cc_dealt_sec",
      "time_ccing_others",
      "level_6_seconds",
      "item_1_time_diff_vs_opp_sec",
      "item0",
      "item1",
      "item2",
      "item3",
      "item4",
      "item5",
      "item6",
      "item7",
      "vision_score",
      "control_wards_bought",
      "wards_cleared",
      "wards_placed",
      "team_gold_pct",
      "gpm",
      "cs",
      "cspm",
      "primary_rune_id",
      "kills_at_15",
      "deaths_at_15",
      "assists_at_15",
      "opp_kills_at_15",
      "opp_deaths_at_15",
      "opp_assists_at_15",
      "opp_kills_on_me_at_15",
      "opp_kills_on_teammates_at_15",
      "gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "team_kills_at_15",
      "team_deaths_at_15",
      "team_gold_diff_at_15",
      "top_gold_diff_at_15",
      "jungle_gold_diff_at_15",
      "mid_gold_diff_at_15",
      "bottom_gold_diff_at_15",
      "support_gold_diff_at_15",
      "reached_31m"
    ],
    "resolved_numeric": [
      "queue_id",
      "duration_seconds",
      "kills",
      "deaths",
      "assists",
      "kda",
      "kill_participation_pct",
      "first_death_seconds",
      "deaths_before_objective_60s",
      "isolated_deaths",
      "solo_deaths",
      "solo_kills",
      "first_blood_kill",
      "first_blood_assist",
      "first_blood_victim",
      "deaths_by_enemy_jungler_at_15",
      "gold_unspent_at_death_avg",
      "bounties_collected",
      "bounties_given",
      "team_kill_bounties_total",
      "teammates_bounties_total",
      "teammates_bounties_with_me",
      "teammates_bounties_without_me",
      "team_bounties_with_me",
      "team_bounties_without_me",
      "team_bounties_presence_pct",
      "team_kill_bounties_count",
      "teammates_bounties_with_me_count",
      "teammates_bounties_without_me_count",
      "team_objective_bounties_total",
      "team_bounties_total",
      "turret_plates_taken",
      "opp_turret_plates_taken",
      "first_tower_kill",
      "first_tower_assist",
      "damage_to_turrets",
      "damage_to_champions",
      "damage_taken",
      "team_damage_pct",
      "damage_taken_pct",
      "damage_self_mitigated",
      "total_cc_dealt_sec",
      "time_ccing_others",
      "level_6_seconds",
      "item_1_time_diff_vs_opp_sec",
      "item0",
      "item1",
      "item2",
      "item3",
      "item4",
      "item5",
      "item6",
      "item7",
      "vision_score",
      "control_wards_bought",
      "wards_cleared",
      "wards_placed",
      "team_gold_pct",
      "gpm",
      "cs",
      "cspm",
      "primary_rune_id",
      "kills_at_15",
      "deaths_at_15",
      "assists_at_15",
      "opp_kills_at_15",
      "opp_deaths_at_15",
      "opp_assists_at_15",
      "opp_kills_on_me_at_15",
      "opp_kills_on_teammates_at_15",
      "gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "team_kills_at_15",
      "team_deaths_at_15",
      "team_gold_diff_at_15",
      "top_gold_diff_at_15",
      "jungle_gold_diff_at_15",
      "mid_gold_diff_at_15",
      "bottom_gold_diff_at_15",
      "support_gold_diff_at_15",
      "reached_31m"
    ],
    "resolved_categorical": [
      "position",
      "champion"
    ]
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
    "min_matches": 20,
    "cohort_col": "cohort",
    "cohort_value": "stability",
    "time_col": "game_start_timestamp",
    "player_col": "player_id",
    "match_col": "match_id",
    "oof_n_splits": 5,
    "prediction_source": "out_of_fold_group_kfold"
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Stage 1 baseline: LightGBM (600 trees, lr=0.03, num_leaves=31), auto features minus leaky",
  "data": {
    "source": "player_match.parquet",
    "path": "E:\\Code\\Portfolio\\lol-ml-cpi-analyzer\\data\\player_match.parquet",
    "rows": 55300,
    "matches": 5530,
    "is_demo": false
  },
  "validation": {
    "n_train": 31820,
    "n_val": 5000,
    "n_test": 10000,
    "train_roc_auc": 0.9996356508819052,
    "val_roc_auc": 0.98660624,
    "stability_prediction_source": "out_of_fold_group_kfold",
    "stability_oof_splits": 5
  }
}
```
