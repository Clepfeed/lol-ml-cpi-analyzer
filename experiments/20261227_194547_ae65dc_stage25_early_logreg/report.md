# Отчёт об эксперименте: stage25_early_logreg

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_194547_ae65dc |
| Модель | stage25_early_logreg |
| Тип модели | logreg |
| Эксперимент | 02b_stage2_5_20k_and_ebm |
| Дата (UTC) | 2026-12-27T19:45:47Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14497 |
| n_train_rows | 144970 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.5A early-clean features only (no turret_dpm / end-of-game bounties_*) \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9315 |
|  | Win LogLoss | `win_logloss` | 0.3343 |
|  | Win Brier | `win_brier` | 0.1025 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | -0.0098 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5000 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.1163 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1395 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.9469 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.9489 |
|  | Within-player score std | `within_player_score_std` | 38.2536 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | 0.0277 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.0031 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -7.1890 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.8172 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.8171 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage25_early_logreg_score_distribution

![stage25_early_logreg_score_distribution](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_score_distribution.png)

Файл: [stage25_early_logreg_score_distribution.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_score_distribution.png)

### stage25_early_logreg_calibration

![stage25_early_logreg_calibration](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_calibration.png)

Файл: [stage25_early_logreg_calibration.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_calibration.png)

### stage25_early_logreg_split_half

![stage25_early_logreg_split_half](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_split_half.png)

Файл: [stage25_early_logreg_split_half.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_split_half.png)

### stage25_early_logreg_top20_features

![stage25_early_logreg_top20_features](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_top20_features.png)

Файл: [stage25_early_logreg_top20_features.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_early_logreg_top20_features.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `validation_metrics.json`: [artifacts/validation_metrics.json](artifacts/validation_metrics.json)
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
      "1v2": 0.5051,
      "2v3": 0.491885,
      "3v4": 0.51264,
      "4v5": 0.49432,
      "5v6": 0.49959500000000007,
      "6v7": 0.49977499999999997,
      "7v8": 0.49562999999999996,
      "8v9": 0.4997999999999999,
      "9v10": 0.5014350000000001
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
      "TOP": -0.013359017792982352,
      "JUNGLE": 0.015716821235284825,
      "MID": -0.026441237225152694,
      "BOTTOM": -0.03933271064114115,
      "SUPPORT": 0.014239252680808868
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
  "player_rank_spearman": 0.09577430144274206,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.07312419080870743,
      "JUNGLE": 0.10343750978780893,
      "BOTTOM": -0.029450006871471666,
      "SUPPORT": 0.2528446267601833,
      "TOP": 0.2785487967738102
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.12596774352043952,
    "role_stratified_mean": 0.13570102345180762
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
  "stage": "2.5A_clean_individual_early",
  "feature_regime": "clean_individual_early",
  "n_features": 49,
  "n_numeric_features": 48,
  "n_categorical_features": 1,
  "train_roc_auc": 0.9406687908622398,
  "val_roc_auc": 0.9458182399999999,
  "excluded_late_features": [
    "bounties_collected",
    "bounties_given",
    "team_bounties_presence_pct",
    "turret_dpm"
  ],
  "stability_prediction_source": "out_of_fold_group_kfold",
  "stability_oof_splits": 5,
  "split_invariants": {
    "train_cohorts": {
      "general": 144970
    },
    "stability_cohort_train_overlap": 0,
    "unknown_role_rows": 0,
    "excluded_stability_matches": 592
  },
  "player_rank_spearman_by_role": {
    "MID": 0.07312419080870743,
    "JUNGLE": 0.10343750978780893,
    "BOTTOM": -0.029450006871471666,
    "SUPPORT": 0.2528446267601833,
    "TOP": 0.2785487967738102
  },
  "player_rank_spearman_role_adjusted": 0.12596774352043952,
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
      "within_player_win_auc": 0.9468868875642186,
      "within_player_on_role_win_auc": 0.9488966481484947,
      "within_player_score_std": 38.253641145918344,
      "on_role_split_half_r": 0.02773457745630733,
      "on_role_split_half_spearman": 0.0031113271754982983,
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -7.18904178406109
    },
    "within_player_win_auc": {
      "mean": 0.9468868875642186,
      "median": 0.9583333333333334,
      "n_players": 151,
      "n_players_for_within_auc": 151,
      "on_role_mean": 0.9488966481484947,
      "on_role_median": 0.9607843137254902,
      "on_role_n_players": 145,
      "reason": null
    },
    "within_player_score_std": {
      "mean": 38.253641145918344,
      "median": 38.45686503275425,
      "overall_std": 39.26765001988432,
      "ratio_mean_to_overall": 0.9741769911504125,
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
      "autofill_score_delta": -7.18904178406109,
      "autofill_score_delta_median": -8.44657543598728,
      "n_players_with_both": 134,
      "n_rows_on_role": 3195,
      "n_rows_off_role": 1064,
      "reason": null
    },
    "on_role_split_half": {
      "r": 0.02773457745630733,
      "spearman": 0.0031113271754982983,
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
      "win_roc_auc": 0.9323497647945991,
      "win_logloss": 0.33254660350645193,
      "win_brier": 0.10179158889024849,
      "rank_spearman": -0.009664177460579923,
      "adjacent_tier_auc": 0.5001494442039508,
      "teammate_corr": 0.8201343396519541,
      "within_tier_teammate_corr
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "02b_stage2_5_20k_and_ebm",
  "model_name": "stage25_early_logreg",
  "model_type": "logreg",
  "feature_mode": "clean_individual_early",
  "features": {
    "resolved_columns": [
      "cspm",
      "dpm",
      "dgr",
      "vision_per_m",
      "wards_placed_per_m",
      "wards_cleared_per_m",
      "control_wards_per_m",
      "cc_per_m",
      "mitigated_per_m",
      "kill_participation_pct",
      "deaths_per_30m",
      "deaths_before_obj_per_30m",
      "isolated_deaths_per_30m",
      "solo_deaths_per_30m",
      "never_died",
      "first_death_sec_filled",
      "gold_unspent_at_death_avg",
      "deaths_by_enemy_jungler_at_15",
      "gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "kills_at_15",
      "deaths_at_15",
      "assists_at_15",
      "opp_kills_on_me_at_15",
      "opp_kills_on_teammates_at_15",
      "level_6_seconds",
      "item_1_time_diff_vs_opp_sec",
      "plates_diff",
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
      "cspm",
      "dpm",
      "dgr",
      "vision_per_m",
      "wards_placed_per_m",
      "wards_cleared_per_m",
      "control_wards_per_m",
      "cc_per_m",
      "mitigated_per_m",
      "kill_participation_pct",
      "deaths_per_30m",
      "deaths_before_obj_per_30m",
      "isolated_deaths_per_30m",
      "solo_deaths_per_30m",
      "never_died",
      "first_death_sec_filled",
      "gold_unspent_at_death_avg",
      "deaths_by_enemy_jungler_at_15",
      "gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "kills_at_15",
      "deaths_at_15",
      "assists_at_15",
      "opp_kills_on_me_at_15",
      "opp_kills_on_teammates_at_15",
      "level_6_seconds",
      "item_1_time_diff_vs_opp_sec",
      "plates_diff",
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
    "excluded_proxy_columns_count": true,
    "excluded_late_features": [
      "bounties_collected",
      "bounties_given",
      "team_bounties_presence_pct",
      "turret_dpm"
    ],
    "champion_one_hot": false
  },
  "model": {
    "kind": "logreg",
    "random_state": 42,
    "n_estimators": null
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
