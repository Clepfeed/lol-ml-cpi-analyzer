# Отчёт об эксперименте: stage25_clean_lgbm

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_194509_bf2a81 |
| Модель | stage25_clean_lgbm |
| Тип модели | lightgbm |
| Эксперимент | 02b_stage2_5_20k_and_ebm |
| Дата (UTC) | 2026-12-27T19:45:09Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14497 |
| n_train_rows | 144970 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.5A full clean_individual features (with turret_dpm + bounties) \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9547 |
|  | Win LogLoss | `win_logloss` | 0.2752 |
|  | Win Brier | `win_brier` | 0.0852 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.0005 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5007 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.1049 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1363 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.9607 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.9605 |
|  | Within-player score std | `within_player_score_std` | 39.3106 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | -0.0018 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.0218 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -7.1827 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.8859 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.8859 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage25_clean_lgbm_score_distribution

![stage25_clean_lgbm_score_distribution](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_score_distribution.png)

Файл: [stage25_clean_lgbm_score_distribution.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_score_distribution.png)

### stage25_clean_lgbm_calibration

![stage25_clean_lgbm_calibration](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_calibration.png)

Файл: [stage25_clean_lgbm_calibration.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_calibration.png)

### stage25_clean_lgbm_split_half

![stage25_clean_lgbm_split_half](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_split_half.png)

Файл: [stage25_clean_lgbm_split_half.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_split_half.png)

### stage25_clean_lgbm_top20_features

![stage25_clean_lgbm_top20_features](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_top20_features.png)

Файл: [stage25_clean_lgbm_top20_features.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_lgbm_top20_features.png)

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
      "1v2": 0.49720499999999995,
      "2v3": 0.49928999999999996,
      "3v4": 0.50048,
      "4v5": 0.50214,
      "5v6": 0.503585,
      "6v7": 0.50359,
      "7v8": 0.49152500000000005,
      "8v9": 0.50643,
      "9v10": 0.502105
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
      "TOP": -0.006555581770670621,
      "JUNGLE": 0.009961473626052732,
      "MID": -0.008225204576884937,
      "BOTTOM": -0.009469496169185914,
      "SUPPORT": 0.01673808395578005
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
  "player_rank_spearman": 0.18624557492976923,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.10178458793886017,
      "JUNGLE": 0.26093077125254743,
      "BOTTOM": 0.05340933449571981,
      "SUPPORT": 0.3951643567928614,
      "TOP": 0.3996409178365137
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.21703609544839667,
    "role_stratified_mean": 0.2421859936633005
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
  "stage": "2.5A_clean_individual",
  "feature_regime": "clean_individual",
  "n_features": 53,
  "n_numeric_features": 52,
  "n_categorical_features": 1,
  "train_roc_auc": 0.9616501343488092,
  "val_roc_auc": 0.96352032,
  "excluded_late_features": [],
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
    "MID": 0.10178458793886017,
    "JUNGLE": 0.26093077125254743,
    "BOTTOM": 0.05340933449571981,
    "SUPPORT": 0.3951643567928614,
    "TOP": 0.3996409178365137
  },
  "player_rank_spearman_role_adjusted": 0.21703609544839667,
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
      "within_player_win_auc": 0.9606639537813819,
      "within_player_on_role_win_auc": 0.9604519718739484,
      "within_player_score_std": 39.31060295264032,
      "on_role_split_half_r": -0.0018029724070182016,
      "on_role_split_half_spearman": 0.021751510521563995,
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -7.182700998869616
    },
    "within_player_win_auc": {
      "mean": 0.9606639537813819,
      "median": 0.970414201183432,
      "n_players": 151,
      "n_players_for_within_auc": 151,
      "on_role_mean": 0.9604519718739484,
      "on_role_median": 0.9736842105263157,
      "on_role_n_players": 145,
      "reason": null
    },
    "within_player_score_std": {
      "mean": 39.31060295264032,
      "median": 39.49510412589279,
      "overall_std": 40.279958951785545,
      "ratio_mean_to_overall": 0.9759345335901279,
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
      "autofill_score_delta": -7.182700998869616,
      "autofill_score_delta_median": -6.312928659428728,
      "n_players_with_both": 134,
      "n_rows_on_role": 3195,
      "n_rows_off_role": 1064,
      "reason": null
    },
    "on_role_split_half": {
      "r": -0.0018029724070182016,
      "spearman": 0.021751510521563995,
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
      "win_roc_auc": 0.9546028888968687,
      "win_logloss": 0.27532396617094523,
      "win_brier": 0.08527621644970013,
      "rank_spearman": 0.0019472389853978389,
      "adjacent_tier_auc": 0.5010101928066005,
      "teammate_corr": 0.8873391103560301,
      "within_tier_teammate_corr": 0.8873193618558886
    },
    "rank": {
      "rank_level": "player_role",
      "n_rank_rows": 9440,
      "n_rank_players": 7635,
      "
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "02b_stage2_5_20k_and_ebm",
  "model_name": "stage25_clean_lgbm",
  "model_type": "lightgbm",
  "feature_mode": "clean_individual",
  "features": {
    "resolved_columns": [
      "cspm",
      "dpm",
      "turret_dpm",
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
      "bounties_given",
      "bounties_collected",
      "team_bounties_presence_pct",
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
      "turret_dpm",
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
      "bounties_given",
      "bounties_collected",
      "team_bounties_presence_pct",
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
    "excluded_late_features": [],
    "champion_one_hot": false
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
