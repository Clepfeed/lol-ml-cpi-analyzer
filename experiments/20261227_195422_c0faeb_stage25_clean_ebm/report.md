# Отчёт об эксперименте: stage25_clean_ebm

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_195422_c0faeb |
| Модель | stage25_clean_ebm |
| Тип модели | ebm |
| Эксперимент | 02b_stage2_5_20k_and_ebm |
| Дата (UTC) | 2026-12-27T19:54:22Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14497 |
| n_train_rows | 144970 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.5 EBM on clean early features (no turret_dpm / late bounties) \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9388 |
|  | Win LogLoss | `win_logloss` | 0.3165 |
|  | Win Brier | `win_brier` | 0.0987 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | -0.0093 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5001 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.0770 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1172 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.9503 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.9530 |
|  | Within-player score std | `within_player_score_std` | 39.1207 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | 0.0098 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.0126 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -7.4920 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.8272 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.8272 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage25_clean_ebm_score_distribution

![stage25_clean_ebm_score_distribution](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_score_distribution.png)

Файл: [stage25_clean_ebm_score_distribution.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_score_distribution.png)

### stage25_clean_ebm_calibration

![stage25_clean_ebm_calibration](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_calibration.png)

Файл: [stage25_clean_ebm_calibration.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_calibration.png)

### stage25_clean_ebm_split_half

![stage25_clean_ebm_split_half](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_split_half.png)

Файл: [stage25_clean_ebm_split_half.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_split_half.png)

### stage25_clean_ebm_top20_features

![stage25_clean_ebm_top20_features](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_top20_features.png)

Файл: [stage25_clean_ebm_top20_features.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_clean_ebm_top20_features.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `ebm_feature_importance.csv`: [artifacts/ebm_feature_importance.csv](artifacts/ebm_feature_importance.csv)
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
      "1v2": 0.50236,
      "2v3": 0.497775,
      "3v4": 0.507695,
      "4v5": 0.4957000000000001,
      "5v6": 0.49905,
      "6v7": 0.49968,
      "7v8": 0.4921650000000001,
      "8v9": 0.50459,
      "9v10": 0.501495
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
      "TOP": -0.0056615434966045194,
      "JUNGLE": 0.002860181984335261,
      "MID": -0.017398512184610453,
      "BOTTOM": -0.026717893632569014,
      "SUPPORT": 0.0002495182820184352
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
  "player_rank_spearman": 0.11112637408988618,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.03462015260815177,
      "JUNGLE": 0.23756080342229596,
      "BOTTOM": 0.006488984564900537,
      "SUPPORT": 0.09689853959671696,
      "TOP": 0.33134200809078146
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.13946503482738068,
    "role_stratified_mean": 0.14138209765656934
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
  "stage": "2.5A_EBM_early_clean",
  "feature_regime": "clean_individual_early",
  "n_features": 49,
  "stability_prediction_source": "pinned_stability_out_of_sample_direct",
  "player_rank_spearman_by_role": {
    "MID": 0.03462015260815177,
    "JUNGLE": 0.23756080342229596,
    "BOTTOM": 0.006488984564900537,
    "SUPPORT": 0.09689853959671696,
    "TOP": 0.33134200809078146
  },
  "player_rank_spearman_role_adjusted": 0.13946503482738068,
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
      "within_player_win_auc": 0.9503040111612011,
      "within_player_on_role_win_auc": 0.9529501209923338,
      "within_player_score_std": 39.12066611660543,
      "on_role_split_half_r": 0.009834380866009173,
      "on_role_split_half_spearman": 0.012570317383151605,
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -7.49198478228613
    },
    "within_player_win_auc": {
      "mean": 0.9503040111612011,
      "median": 0.9632352941176471,
      "n_players": 151,
      "n_players_for_within_auc": 151,
      "on_role_mean": 0.9529501209923338,
      "on_role_median": 0.962962962962963,
      "on_role_n_players": 145,
      "reason": null
    },
    "within_player_score_std": {
      "mean": 39.12066611660543,
      "median": 39.47605471026194,
      "overall_std": 40.07868820117242,
      "ratio_mean_to_overall": 0.9760964710282367,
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
      "autofill_score_delta": -7.49198478228613,
      "autofill_score_delta_median": -8.685385230651068,
      "n_players_with_both": 134,
      "n_rows_on_role": 3195,
      "n_rows_off_role": 1064,
      "reason": null
    },
    "on_role_split_half": {
      "r": 0.009834380866009173,
      "spearman": 0.012570317383151605,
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
      "win_roc_auc": 0.9389790110600402,
      "win_logloss": 0.3162680260082658,
      "win_brier": 0.09863591545961826,
      "rank_spearman": -0.008791404474092095,
      "adjacent_tier_auc": 0.5002414406427028,
      "teammate_corr": 0.8294634478238605,
      "within_tier_teammate_corr": 0.8294333188098568
    },
    "rank": {
      "rank_level": "player_role",
      "n_rank_rows": 9440,
      "n_rank_players": 7635,
      "adjacent_tier_pairs": {
        "1v2": 0.5038552321007082,
        "2v3": 0.4968657057881492,
        "3v4": 0.5084490481522956,
        "4v5": 0.4957406402604449,
        "5v6": 0.49862886597938144,
        "6v7": 0.5011105263157895,
        "7v8": 0.49170374389582205,
        "8v9": 0.5034617471513836,
        "9v10": 0.5023574561403509
      },
      "tier_counts":
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "02b_stage2_5_20k_and_ebm",
  "model_name": "stage25_clean_ebm",
  "model_type": "ebm",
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
    ]
  },
  "model": {
    "kind": "ExplainableBoostingClassifier",
    "interactions": 0,
    "outer_bags": 2,
    "max_rounds": 1500,
    "learning_rate": 0.04,
    "random_state": 42
  },
  "stability": {
    "prediction_source": "pinned_stability_out_of_sample_direct",
    "min_matches": 20
  }
}
```
