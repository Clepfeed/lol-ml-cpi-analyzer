# Отчёт об эксперименте: stage26_skill_enhanced

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261228_171402_73be5e |
| Модель | stage26_skill_enhanced |
| Тип модели | skill_head_v26_timeline_role_z |
| Эксперимент | 02c_stage2_6_skill_and_diag |
| Дата (UTC) | 2026-12-28T17:14:02Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 13644 |
| n_train_rows | 136440 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.6 Skill Head enhanced: pre-15m timeline features + role Z-scores (AFK-clean train) \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | — |
|  | Win LogLoss | `win_logloss` | — |
|  | Win Brier | `win_brier` | — |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.7502 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.6129 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.9722 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.9580 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.4920 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.4871 |
|  | Within-player score std | `within_player_score_std` | 1.1252 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | 0.9749 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.9642 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -0.2718 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.7352 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.1267 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage26_skill_enhanced_score_distribution

![stage26_skill_enhanced_score_distribution](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_skill_enhanced_score_distribution.png)

Файл: [stage26_skill_enhanced_score_distribution.png](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_skill_enhanced_score_distribution.png)

### stage26_skill_enhanced_split_half

![stage26_skill_enhanced_split_half](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_skill_enhanced_split_half.png)

Файл: [stage26_skill_enhanced_split_half.png](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_skill_enhanced_split_half.png)

### stage26_skill_enhanced_top20_features

![stage26_skill_enhanced_top20_features](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_skill_enhanced_top20_features.png)

Файл: [stage26_skill_enhanced_top20_features.png](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_skill_enhanced_top20_features.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `skill_head_feature_importance.csv`: [artifacts/skill_head_feature_importance.csv](artifacts/skill_head_feature_importance.csv)
- `skill_head_top20.csv`: [artifacts/skill_head_top20.csv](artifacts/skill_head_top20.csv)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- `stability_predictions.parquet`: [artifacts/stability_predictions.parquet](artifacts/stability_predictions.parquet)
- `feature_importance.csv`: [artifacts/feature_importance.csv](artifacts/feature_importance.csv)
- Конфиг: [config.json](config.json)
- Метрики: [metrics.json](metrics.json)
- Ссылки на графики: [figures.json](figures.json)

## Детали оценки

```json
{
  "n_eval": 10000,
  "eval_seed": 42,
  "win_reason": "missing_win_column_or_win_prob",
  "rank": {
    "rank_level": "player_role",
    "n_rank_rows": 10000,
    "n_rank_players": 8084,
    "adjacent_tier_pairs": {
      "1v2": 0.6503399999999999,
      "2v3": 0.64108,
      "3v4": 0.6497700000000001,
      "4v5": 0.622175,
      "5v6": 0.575055,
      "6v7": 0.6044750000000001,
      "7v8": 0.6655599999999999,
      "8v9": 0.5627500000000001,
      "9v10": 0.5446500000000001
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
      "TOP": 0.6990404539598517,
      "JUNGLE": 0.739963854344341,
      "MID": 0.7589485459603097,
      "BOTTOM": 0.7977467754801746,
      "SUPPORT": 0.7552730911565796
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
  "player_rank_spearman": 0.9233471323090909,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.843472808998607,
      "JUNGLE": 0.8878555604379905,
      "BOTTOM": 0.9593714102876023,
      "SUPPORT": 0.9432467213867918,
      "TOP": 0.9249887479347665
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.9214743769807797,
    "role_stratified_mean": 0.9117870498091516
  },
  "player_rank_spearman_by_role": {
    "MID": 0.843472808998607,
    "JUNGLE": 0.8878555604379905,
    "BOTTOM": 0.9593714102876023,
    "SUPPORT": 0.9432467213867918,
    "TOP": 0.9249887479347665
  },
  "player_rank_spearman_role_adjusted": 0.9214743769807797,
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
      "within_player_win_auc": 0.4919593436114119,
      "within_player_on_role_win_auc": 0.48705133939496376,
      "within_player_score_std": 1.1251668593956694,
      "on_role_split_half_r": 0.9748958768018752,
      "on_role_split_half_spearman": 0.9642197374817695,
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -0.2717595177903489
    },
    "within_player_win_auc": {
      "mean": 0.4919593436114119,
      "median": 0.5,
      "n_players": 151,
      "n_players_for_within_auc": 151,
      "on_role_mean": 0.48705133939496376,
      "on_role_median": 0.4888888888888889,
      "on_role_n_players": 145,
      "reason": null
    },
    "within_player_score_std": {
      "mean": 1.1251668593956694,
      "median": 1.1429656843021123,
      "overall_std": 2.1537711066090215,
      "ratio_mean_to_overall": 0.5224171017723301,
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
      "autofill_score_delta": -0.2717595177903489,
      "autofill_score_delta_median": -0.25255848214802734,
      "n_players_with_both": 134,
      "n_rows_on_role": 3195,
      "n_rows_off_role": 1064,
      "reason": null
    },
    "on_role_split_half": {
      "r": 0.9748958768018752,
      "spearman": 0.9642197374817695,
      "n_players": 120,
      "n_on_role_players": 120,
      "n_rows_on_role": 2803,
      "min_matches": 16,
      "reason": null
    }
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
  "test_no_afk": {
    "available": true,
    "reason": null,
    "n_rows": 9440,
    "n_matches": 944,
    "n_excluded_rows": 560,
    "n_excluded_matches": 56,
    "metrics": {
      "rank_spearman": 0.7455047976443168,
      "adjacent_tier_auc": 0.6140576152397987,
      "teammate_corr": 0.7300288839977089,
      "within_tier_teammate_corr": 0.11556894229768647
    },
    "rank": {
      "rank_level": "player_role",
      "n_rank_rows": 9440,
      "n_rank_players": 7635,
      "adjacent_tier_pairs": {
        "1v2": 0.6640965119328612,
        "2v3": 0.6302505147563486,
        "3v4": 0.6548544232922733,
        "4v5": 0.6236950623982638,
        "5v6": 0.5701237113402061,
        "6v7": 0.6038578947368421,
        "7v8": 0.6645849158979924,
        "8v9": 0.5667769940314704,
        "9v10": 0.5482785087719299
      },
      "tier_counts": {
        "Iron": 820,
        "Bronze": 930,
        "Silver": 940,
        "Gold": 950,
        "Platinum": 970,
        "Emerald": 1000,
        "Diamond": 950,
        "Master": 970,
        "Grandmaster": 950,
        "Challenger": 960
      },
      "role_stratified"
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "02c_stage2_6_skill_and_diag",
  "model_name": "stage26_skill_enhanced",
  "model_type": "lightgbm_regressor",
  "target": "tier_numeric (1..10, target only, never in X)",
  "feature_variant": "enhanced",
  "features": {
    "resolved_columns": [
      "cspm",
      "vision_per_m",
      "wards_placed_per_m",
      "wards_cleared_per_m",
      "control_wards_per_m",
      "level_6_seconds",
      "first_death_sec_filled",
      "never_died",
      "deaths_per_30m",
      "isolated_deaths_per_30m",
      "gold_unspent_at_death_avg",
      "dpm",
      "dgr",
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
      "sup_roam_presence_15_pct",
      "jg_lane_pressure_15_pct",
      "cs_at_5",
      "cs_at_10",
      "cs_at_15",
      "xp_at_5",
      "xp_at_10",
      "xp_at_15",
      "cs_diff_at_10",
      "cs_diff_at_15",
      "xp_diff_at_10",
      "xp_diff_at_15",
      "gold_hoarding_early_15_pct",
      "roam_entropy_15",
      "roam_zone_changes_15",
      "support_jg_roam_entropy_15",
      "support_jg_roam_zone_changes_15",
      "cspm_role_z",
      "vision_per_m_role_z",
      "wards_cleared_per_m_role_z",
      "dpm_role_z",
      "deaths_per_30m_role_z",
      "lane_minions_first_10m_role_z",
      "position"
    ],
    "resolved_numeric": [
      "cspm",
      "vision_per_m",
      "wards_placed_per_m",
      "wards_cleared_per_m",
      "control_wards_per_m",
      "level_6_seconds",
      "first_death_sec_filled",
      "never_died",
      "deaths_per_30m",
      "isolated_deaths_per_30m",
      "gold_unspent_at_death_avg",
      "dpm",
      "dgr",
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
      "sup_roam_presence_15_pct",
      "jg_lane_pressure_15_pct",
      "cs_at_5",
      "cs_at_10",
      "cs_at_15",
      "xp_at_5",
      "xp_at_10",
      "xp_at_15",
      "cs_diff_at_10",
      "cs_diff_at_15",
      "xp_diff_at_10",
      "xp_diff_at_15",
      "gold_hoarding_early_15_pct",
      "roam_entropy_15",
      "roam_zone_changes_15",
      "support_jg_roam_entropy_15",
      "support_jg_roam_zone_changes_15",
      "cspm_role_z",
      "vision_per_m_role_z",
      "wards_cleared_per_m_role_z",
      "dpm_role_z",
      "deaths_per_30m_role_z",
      "lane_minions_first_10m_role_z"
    ],
    "resolved_categorical": [
      "position"
    ]
  },
  "timeline": {
    "source": "timeline_frames.parquet",
    "minute_min": 1,
    "minute_max": 15,
    "features": [
      "cs_at_5",
      "cs_at_10",
      "cs_at_15",
      "xp_at_5",
      "xp_at_10",
      "xp_at_15",
      "cs_diff_at_10",
      "cs_diff_at_15",
      "xp_diff_at_10",
      "xp_diff_at_15",
      "gold_hoarding_early_15_pct",
      "roam_entropy_15",
      "roam_zone_changes_15",
      "support_jg_roam_entropy_15",
      "support_jg_roam_zone_changes_15"
    ]
  },
  "role_z": {
    "method": "per_role_zscore_fit_on_train_only",
    "position_col": "position",
    "base_columns": [
      "cspm",
      "vision_per_m",
      "wards_cleared_per_m",
      "dpm",
      "deaths_per_30m",
      "lane_minions_first_10m"
    ],
    "n_train_rows": 136440,
    "stats": {
      "cspm": {
        "BOTTOM": {
          "n_train": 27288,
          "mean": 7.309921353242698,
          "std": 1.4599898401250024
        },
        "JUNGLE": {
          "n_train": 27288,
          "mean": 6.81837453242493,
          "std": 1.300330472701677
        },
        "MID": {
          "n_train": 27288,
          "mean": 6.95624930213405,
          "std": 1.4738897029152227
        },
        "SUPPORT": {
          "n_train": 27288,
          "mean": 1.2477930849567749,
          "std": 0.6324123453210144
        },
        "TOP": {
          "n_train": 27288,
          "mean": 6.9366994358817,
          "std": 1.4419335996769964
        },
        "__global__": {
          "n_train": 136440,
          "mean": 5.853807541728031,
          "std": 2.6505832258345974
        }
      },
      "vision_per_m": {
        "BOTTOM": {
          "n_train": 27288,
          "mean": 0.6651185606697294,
          "std": 0.25273320858403825
        },
        "JUNGLE": {
          "n_train": 27288,
          "mean": 0.9040880281468174,
          "std": 0.3301387846087769
        },
        "MID": {
          "n_train": 27288,
          "mean": 0.6992656752523836,
          "std": 0.26395443172682903
        },
        "SUPPORT": {
          "n_train": 27288,
          "mean": 2.4606787482132444,
          "std": 0.764894201198168
        },
        "TOP": {
          "n_train": 27288,
          "mean": 0.7801636029107071,
          "std": 0.25923474977794164
        },
        "__global__": {
          "n_train": 136440,
          "mean": 1.1018629230385764,
          "std": 0.804564406212787
        }
      },
      "wards_cleared_per_m": {
        "BOTTOM": {
          "n_train": 27288,
          "mean": 0.07989704298319097,
          "std": 0.07657572162058028
        },
        "JUNGLE": {
          "n_train": 27288,
          "mean": 0.11450485282598723,
          "std": 0.09930491712425914
        },
        "MID": {
          "n_train": 27288,
          "mean": 0.05656977231612842,
          "std": 0.061403508061471025
        },
        "SUPPORT": {
          "n_train": 27288,
          "mean": 0.21614966600666768,
          "std": 0.13095890214075206
        },
        "TOP": {
          "n_train": 27288,
          "mean": 0.04550218974980346,
          "std": 0.05281007658002584
        },
        "__global__": {
          "n_train": 136440,
          "mean": 0.10252470477635556,
          "std": 0.1080411279326602
        }
      },
      "dpm": {
        "BOTTOM": {
          "n_train": 27288,
          "mean": 885.6901105400316,
          "std": 380.39501582988544
        },
        "JUNGLE": {
          "n_train": 27288,
          "mean": 719.3853565360546,
          "std": 306.0226029126608
        },
        "MID": {
          "n_train": 27288,
          "mean": 890.9801274299134,
          "std": 327.8423947506185
        },
        "SUPPORT": {
          "n_train": 27288,
          "mean": 444.0765366563763,
          "std": 240.3602437355814
        },
        "TOP": {
          "n_train": 27288,
          "mean": 829.7039884455747,
          "std": 318.07678706737164
        },
        "__global__": {
          "n_train": 136440,
          "mean": 753.9672239215901,
          "std": 358.84937851143735
        }
      },
      "deaths_per_30m": {
        "BOTTOM": {
          "n_train": 27288,
          "mean": 7.005667024015538,
          "std": 3.230734099113038
        },
        "JUNGLE": {
          "n_train": 27288,
          "mean": 6.030568880462002,
          "std": 3.122023629169454
        },
        "MID": {
          "n_train": 27288,
          "mean": 6.488553236739327,
          "std": 3.218787448055289
        },
        "SUPPORT": {
          "n_train": 27288,
          "mean": 6.744869646281979,
          "std": 3.274196002098411
        },
        "TOP": {
          "n_train": 27288,
          "mean": 6.596829178330374,
          "std": 3.1487990446685243
        },
        "__global__": {
          "n_train": 136440,
          "mean": 6.573297593165843,
          "std": 3.2155631535103923
        }
      },
      "lane_minions_first_10m": {
        "BOTTOM": 
...
```
