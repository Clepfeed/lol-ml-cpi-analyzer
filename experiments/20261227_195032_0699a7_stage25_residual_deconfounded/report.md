# Отчёт об эксперименте: stage25_residual_deconfounded

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_195032_0699a7 |
| Модель | stage25_residual_deconfounded |
| Тип модели | lightgbm |
| Эксперимент | 02b_stage2_5_20k_and_ebm |
| Дата (UTC) | 2026-12-27T19:50:32Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14497 |
| n_train_rows | 144970 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.5B early-clean residual-xG deconfounded: stats residualised OOF vs allies_gd15/allies_kills_15/duration/my_lane_support_balance_15_pct/position \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9048 |
|  | Win LogLoss | `win_logloss` | 0.3906 |
|  | Win Brier | `win_brier` | 0.1244 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.0218 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5032 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.1575 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1838 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.9211 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.9227 |
|  | Within-player score std | `within_player_score_std` | 33.7470 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | 0.0309 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.0302 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -5.5612 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.7629 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.7625 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage25_residual_deconfounded_score_distribution

![stage25_residual_deconfounded_score_distribution](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_score_distribution.png)

Файл: [stage25_residual_deconfounded_score_distribution.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_score_distribution.png)

### stage25_residual_deconfounded_calibration

![stage25_residual_deconfounded_calibration](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_calibration.png)

Файл: [stage25_residual_deconfounded_calibration.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_calibration.png)

### stage25_residual_deconfounded_split_half

![stage25_residual_deconfounded_split_half](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_split_half.png)

Файл: [stage25_residual_deconfounded_split_half.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_split_half.png)

### stage25_residual_deconfounded_top20_features

![stage25_residual_deconfounded_top20_features](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_top20_features.png)

Файл: [stage25_residual_deconfounded_top20_features.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_residual_deconfounded_top20_features.png)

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
      "1v2": 0.5024200000000001,
      "2v3": 0.499625,
      "3v4": 0.497815,
      "4v5": 0.5024150000000001,
      "5v6": 0.49377500000000013,
      "6v7": 0.517055,
      "7v8": 0.495035,
      "8v9": 0.52063,
      "9v10": 0.4996650000000001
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
      "TOP": 0.004234984400240838,
      "JUNGLE": 0.031428638757408325,
      "MID": 0.012245218085897019,
      "BOTTOM": -0.006281654632139289,
      "SUPPORT": 0.06720347642546655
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
  "player_rank_spearman": 0.2096523461020946,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.13821275625382065,
      "JUNGLE": 0.29974523956192173,
      "BOTTOM": 0.11530426419169414,
      "SUPPORT": 0.47767951941819065,
      "TOP": 0.2613817735133964
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.23536555655010968,
    "role_stratified_mean": 0.25846471058780474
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
  "stage": "2.5B_residual_deconfounded",
  "n_features": 49,
  "feature_regime": "clean_individual_early",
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
    "duration_seconds",
    "my_lane_support_balance_15_pct"
  ],
  "new_confounder": "my_lane_support_balance_15_pct",
  "residualizer_oof_splits": 5,
  "residualizer_group_col": "match_id",
  "residualization_oof_r2": {
    "dpm": 0.3328874196549536,
    "dgr": 0.2772366682252483,
    "cspm": 0.773161077046605,
    "kill_participation_pct": 0.25497560763920757,
    "deaths_per_30m": 0.18894531795938374,
    "gold_diff_at_15": 0.11265401486553261,
    "plates_diff": 0.20053820176512593
  },
  "stability_prediction_source": "out_of_fold_group_kfold",
  "stability_oof_splits": 5,
  "player_rank_spearman_by_role": {
    "MID": 0.13821275625382065,
    "JUNGLE": 0.29974523956192173,
    "BOTTOM": 0.11530426419169414,
    "SUPPORT": 0.47767951941819065,
    "TOP": 0.2613817735133964
  },
  "player_rank_spearman_role_adjusted": 0.23536555655010968,
  "stability_diagnostics": {
    "reason": null,
    "alignment": "row_index_labels",
    "n_rows": 4259,
    "n_players": 151,
    "n_players_for_within_auc": 151,
    "n_on_role_players": 120,
    "params": {
      "min_games_for_auc": 10,
      "min_wins_for_auc": 3,
      "min_losses_for_auc": 3,
      "on_role_min_matches": 16,
      "on_role_min_players": 3
    },
    "metrics": {
      "within_player_win_auc": 0.9211418899957623,
      "within_player_on_role_win_auc": 0.9226606349857008,
      "within_player_score_std": 33.747005897874224,
      "on_role_split_half_r": 0.030878369479894512,
      "on_role_split_half_spearman": 0.030196541426487943,
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -5.561230986429933
    },
    "within_player_win_auc": {
      "mean": 0.9211418899957623,
      "median": 0.9333333333333333,
      "n_players": 151,
      "n_players_for_within_auc": 151,
      "on_role_mean": 0.9226606349857008,
      "on_role_median": 0.9333333333333333,
      "on_role_n_players": 145,
      "reason": null
    },
    "within_player_score_std": {
      "mean": 33.747005897874224,
      "median": 33.98117703131323,
      "overall_std": 34.6949323903548,
      "ratio_mean_to_overall": 0.9726782435597395,
      "n_players": 151,
      "reason": null
    },
    "autofill": {
      "dominant_role_counts": {
        "BOTTOM": 23,
        "JUNGLE": 31,
        "MID": 45,
        "SUPPORT": 20,
        "TOP": 32
      },
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -5.561230986429933,
      "autofill_score_delta_median": -7.279391685499768,
      "n_players_with_both": 134,
      "n_rows_on_role": 3195,
      "n_rows_off_role": 1064,
      "reason": null
    },
    "on_role_split_half": {
      "r": 0.030878369479894512,
      "spearman": 0.030196541426487943,
      "n_players": 120,
      "n_on_role_players": 120,
      "n_rows_on_role": 2803,
      "min_matches": 16,
      "reason": null
    }
  },
  "test_no_afk": {
    "available": true,
    "reason": null,
    "n_rows": 9440,
    "n_matches": 944,
    "n_excluded_rows": 560,
    "n_excluded_matches": 56,
    "metrics": {
   
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "02b_stage2_5_20k_and_ebm",
  "model_name": "stage25_residual_deconfounded",
  "model_type": "lightgbm",
  "feature_mode": "clean_individual_early + OOF residual deconfounding",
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
    "confounders_numeric": [
      "allies_gd15",
      "allies_kills_15",
      "duration_seconds",
      "my_lane_support_balance_15_pct"
    ],
    "confounders": [
      "position",
      "allies_gd15",
      "allies_kills_15",
      "duration_seconds",
      "my_lane_support_balance_15_pct"
    ],
    "n_splits": 5,
    "group_col": "match_id",
    "oof_on_train_then_fold_average_predict_val_test": true,
    "new_confounder": "my_lane_support_balance_15_pct"
  },
  "features": {
    "resolved_columns": [
      "resid_cspm",
      "resid_dpm",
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
      "my_lane_support_balance_15_pct",
      "sup_roam_presence_15_pct",
      "jg_lane_pressure_15_pct",
      "ally_jg_my_lane_presence_15_pct",
      "enemy_jg_my_lane_presence_15_pct",
      "ally_sup_my_lane_presence_15_pct",
      "enemy_sup_my_lane_presence_15_pct",
      "lane_minions_first_10m",
      "jungle_cs_first_10m",
      "max_cs_adv_lane_opp",
      "effective_heal_and_shielding",
      "save_ally_from_death",
      "control_ward_river_enemy_half_pct",
      "dodge_skillshots_small_window",
      "land_skillshots_early",
      "hoarding_1400g_minutes_pct",
      "dead_time_pct",
      "first_dragon_presence",
      "first_voidgrubs_presence",
      "position"
    ],
    "resolved_numeric": [
      "resid_cspm",
      "resid_dpm",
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
      "my_lane_support_balance_15_pct",
      "sup_roam_presence_15_pct",
      "jg_lane_pressure_15_pct",
      "ally_jg_my_lane_presence_15_pct",
      "enemy_jg_my_lane_presence_15_pct",
      "ally_sup_my_lane_presence_15_pct",
      "enemy_sup_my_lane_presence_15_pct",
      "lane_minions_first_10m",
      "jungle_cs_first_10m",
      "max_cs_adv_lane_opp",
      "effective_heal_and_shielding",
      "save_ally_from_death",
      "control_ward_river_enemy_half_pct",
      "dodge_skillshots_small_window",
      "land_skillshots_early",
      "hoarding_1400g_minutes_pct",
      "dead_time_pct",
      "first_dragon_presence",
      "first_voidgrubs_presence"
    ],
    "resolved_categorical": [
      "position"
    ],
    "excluded_late_features": [
      "bounties_collected",
      "bounties_given",
      "team_bounties_presence_pct",
      "turret_dpm"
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
  "stability": {
    "prediction_source": "out_of_fold_group_kfold",
    "oof_n_splits": 5,
    "min_matches": 20
  }
}
```
