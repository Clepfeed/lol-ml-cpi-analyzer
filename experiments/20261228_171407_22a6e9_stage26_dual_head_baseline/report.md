# Отчёт об эксперименте: stage26_dual_head_baseline

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261228_171407_22a6e9 |
| Модель | stage26_dual_head_baseline |
| Тип модели | dual_head_skill_impact_v26_baseline |
| Эксперимент | 02c_stage2_6_skill_and_diag |
| Дата (UTC) | 2026-12-28T17:14:07Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 13644 |
| n_train_rows | 136440 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.6 Dual-Head (baseline skill head, AFK-clean train): alpha_impact=0.5 \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.7863 |
|  | Win LogLoss | `win_logloss` | 0.5584 |
|  | Win Brier | `win_brier` | 0.1887 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.5132 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5602 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.8999 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.9006 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.8746 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.8742 |
|  | Within-player score std | `within_player_score_std` | 6.7355 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | 0.8573 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.8408 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -1.8254 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.7376 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.6062 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage26_dual_head_baseline_score_distribution

![stage26_dual_head_baseline_score_distribution](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_dual_head_baseline_score_distribution.png)

Файл: [stage26_dual_head_baseline_score_distribution.png](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_dual_head_baseline_score_distribution.png)

### stage26_dual_head_baseline_calibration

![stage26_dual_head_baseline_calibration](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_dual_head_baseline_calibration.png)

Файл: [stage26_dual_head_baseline_calibration.png](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_dual_head_baseline_calibration.png)

### stage26_dual_head_baseline_split_half

![stage26_dual_head_baseline_split_half](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_dual_head_baseline_split_half.png)

Файл: [stage26_dual_head_baseline_split_half.png](../../reports/figures/02c_stage2_6_skill_and_diag/stage26_dual_head_baseline_split_half.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `alpha_search.csv`: [artifacts/alpha_search.csv](artifacts/alpha_search.csv)
- `skill_head_feature_importance.csv`: [artifacts/skill_head_feature_importance.csv](artifacts/skill_head_feature_importance.csv)
- `skill_head_top20.csv`: [artifacts/skill_head_top20.csv](artifacts/skill_head_top20.csv)
- `impact_head_feature_importance.csv`: [artifacts/impact_head_feature_importance.csv](artifacts/impact_head_feature_importance.csv)
- `impact_head_top20.csv`: [artifacts/impact_head_top20.csv](artifacts/impact_head_top20.csv)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- `stability_predictions.parquet`: [artifacts/stability_predictions.parquet](artifacts/stability_predictions.parquet)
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
      "1v2": 0.5865950000000001,
      "2v3": 0.5784699999999999,
      "3v4": 0.57724,
      "4v5": 0.5648899999999999,
      "5v6": 0.536455,
      "6v7": 0.5654299999999999,
      "7v8": 0.5660800000000001,
      "8v9": 0.5551550000000001,
      "9v10": 0.511435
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
      "TOP": 0.47147929968040014,
      "JUNGLE": 0.5047275846850593,
      "MID": 0.5170633124555488,
      "BOTTOM": 0.5204650201774905,
      "SUPPORT": 0.5523545313148608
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
  "player_rank_spearman": 0.896289038376005,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.8464192049652582,
      "JUNGLE": 0.8494475263517512,
      "BOTTOM": 0.9513849677461864,
      "SUPPORT": 0.8872272531824397,
      "TOP": 0.8937927594292836
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.8942060121013691,
    "role_stratified_mean": 0.8856543423349839
  },
  "player_rank_spearman_by_role": {
    "MID": 0.8464192049652582,
    "JUNGLE": 0.8494475263517512,
    "BOTTOM": 0.9513849677461864,
    "SUPPORT": 0.8872272531824397,
    "TOP": 0.8937927594292836
  },
  "player_rank_spearman_role_adjusted": 0.8942060121013691,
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
      "within_player_win_auc": 0.874636325092007,
      "within_player_on_role_win_auc": 0.8742016975900014,
      "within_player_score_std": 6.735476026139589,
      "on_role_split_half_r": 0.8572673748298446,
      "on_role_split_half_spearman": 0.840829224251684,
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -1.8254084966114519
    },
    "within_player_win_auc": {
      "mean": 0.874636325092007,
      "median": 0.886904761904762,
      "n_players": 151,
      "n_players_for_within_auc": 151,
      "on_role_mean": 0.8742016975900014,
      "on_role_median": 0.8816568047337278,
      "on_role_n_players": 145,
      "reason": null
    },
    "within_player_score_std": {
      "mean": 6.735476026139589,
      "median": 6.696151219278863,
      "overall_std": 8.777917433171138,
      "ratio_mean_to_overall": 0.767320503686523,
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
      "autofill_score_delta": -1.8254084966114519,
      "autofill_score_delta_median": -1.9512841221571122,
      "n_players_with_both": 134,
      "n_rows_on_role": 3195,
      "n_rows_off_role": 1064,
      "reason": null
    },
    "on_role_split_half": {
      "r": 0.8572673748298446,
      "spearman": 0.840829224251684,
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
      "win_roc_auc": 0.7866704520970985,
      "win_logloss": 0.5580128291854433,
      "win_brier": 0.18867650588591306,
      "rank_spearman": 0.5094920572510823,
      "adjacent_tier_auc": 0.5610522323491741,
      "teammate_corr": 0.735868592284094,
      "within_tier_teammate_corr": 0.6049737452818036
    },
    "rank": {
      "rank_level": "player_role",
      "n_rank_rows": 9440,
      "n_rank_players": 7635,
      "adjacent_tier_pairs": {
        "1v2": 0.5916207710464202,
        "2v3": 0.5758979638526653,
        "3v4": 0.5782978723404255,
        "4v5": 0.5654747693977212,
        "5v6": 0.5352628865979382,
        "6v7": 0.5668052631578947,
        "7v8": 0.5645252306022788,
        "8v9": 0.557807921866522,
        "9v10": 0.5137774122807016
      },
      "tier_counts": {
        "Iron": 820,
        "Bronze": 930,
        "Silver": 940,
        "Gold": 950,
        "Platinum": 970,
        "Emerald": 1000,
        "Diamond": 950,
        "Mast
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "02c_stage2_6_skill_and_diag",
  "model_name": "stage26_dual_head_baseline",
  "model_type": "dual_head_skill_impact",
  "impact_head": {
    "model": "early-clean residual-xG LightGBM",
    "features": [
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
    ]
  },
  "skill_head": {
    "model": "LightGBMRegressor",
    "target": "tier_numeric (1..10, target only, never in X)",
    "features": [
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
      "position"
    ],
    "variant": "baseline"
  },
  "combination": {
    "alpha_grid": [
      0.2,
      0.3,
      0.4,
      0.45,
      0.5,
      0.6,
      0.7
    ],
    "selected_alpha_impact": 0.5,
    "selected_alpha_skill": 0.5,
    "selection_metric": "max val_rank_spearman among alpha with val_win_roc_auc >= 0.78 (tie-break min |val within_tier_teammate_corr|)",
    "min_val_win_roc_auc": 0.78,
    "win_calibration": "Platt LogisticRegression fitted on train OOF combined score only"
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
          "mean":
...
```
