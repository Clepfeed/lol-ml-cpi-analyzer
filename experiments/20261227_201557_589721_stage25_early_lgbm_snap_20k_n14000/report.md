# Отчёт об эксперименте: stage25_early_lgbm_snap_20k_n14000

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_201557_589721 |
| Модель | stage25_early_lgbm_snap_20k_n14000 |
| Тип модели | lightgbm |
| Эксперимент | scaling_snap_20k |
| Дата (UTC) | 2026-12-27T20:15:57Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14000 |
| n_train_rows | 140000 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.5 early-clean scaling study (14000 train matches) \| dataset_tag=snap_20k |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9448 |
|  | Win LogLoss | `win_logloss` | 0.3025 |
|  | Win Brier | `win_brier` | 0.0946 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | -0.0040 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5000 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.1127 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.1404 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.8393 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.8393 |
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
      "1v2": 0.4998149999999999,
      "2v3": 0.49471499999999996,
      "3v4": 0.5089699999999999,
      "4v5": 0.49659000000000003,
      "5v6": 0.4998250000000001,
      "6v7": 0.5037649999999999,
      "7v8": 0.49179500000000004,
      "8v9": 0.502455,
      "9v10": 0.501845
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
      "TOP": -0.009967524543062803,
      "JUNGLE": 0.0056405262810026125,
      "MID": -0.01575073399171485,
      "BOTTOM": -0.015849452196782812,
      "SUPPORT": 0.015946160884819167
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
  "player_rank_spearman": -0.000679580665499083,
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
  "model_family": "stage25_lightgbm",
  "stage": "2.5A_early_clean_scaling",
  "dataset_tag": "snap_20k",
  "n_train_matches": 14000,
  "n_train_rows": 140000,
  "n_val_matches": 500,
  "n_test_matches": 1000,
  "n_features": 49,
  "step_label": "14000 train matches"
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "scaling_snap_20k",
  "model_name": "stage25_early_lgbm_snap_20k_n14000",
  "model_type": "lightgbm",
  "model_family": "stage25_lightgbm",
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
    "excluded_late_features": [
      "turret_dpm",
      "bounties_given",
      "bounties_collected",
      "team_bounties_presence_pct"
    ]
  },
  "model": {
    "kind": "lightgbm",
    "n_estimators": 400,
    "learning_rate": 0.04,
    "num_leaves": 15,
    "max_depth": -1,
    "min_child_samples": 60,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "verbose": -1,
    "random_state": 42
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
    "n_features": 49
  },
  "stability": {
    "prediction_source": "out_of_sample_pinned_stability",
    "pinned_matches": 3408,
    "min_matches": 20
  }
}
```
