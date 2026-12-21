# Отчёт об эксперименте: stage2_dual_head_skill_impact

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261221_151444_622f0c |
| Модель | stage2_dual_head_skill_impact |
| Тип модели | dual_head_skill_impact |
| Эксперимент | 02_stage2_clean_and_skill |
| Дата (UTC) | 2026-12-21T15:14:44Z |
| Источник данных | player_match.parquet |
| Dataset tag | full |
| n_train_matches | 3182 |
| n_train_rows | 31820 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 34 |
| Заметка | Stage 2C dual-head Skill+Impact: alpha_impact=0.3 chosen on val, standardized heads -> 0..100 (~56 mean), train-only Platt calibration \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.6751 |
|  | Win LogLoss | `win_logloss` | 0.6431 |
|  | Win Brier | `win_brier` | 0.2264 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.5968 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5775 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.9566 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.9502 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.6617 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage2_dual_head_skill_impact_score_distribution

![stage2_dual_head_skill_impact_score_distribution](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_impact_score_distribution.png)

Файл: [stage2_dual_head_skill_impact_score_distribution.png](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_impact_score_distribution.png)

### stage2_dual_head_skill_impact_calibration

![stage2_dual_head_skill_impact_calibration](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_impact_calibration.png)

Файл: [stage2_dual_head_skill_impact_calibration.png](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_impact_calibration.png)

### stage2_dual_head_skill_impact_split_half

![stage2_dual_head_skill_impact_split_half](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_impact_split_half.png)

Файл: [stage2_dual_head_skill_impact_split_half.png](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_impact_split_half.png)

### stage2_dual_head_impact_head_top15

![stage2_dual_head_impact_head_top15](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_impact_head_top15.png)

Файл: [stage2_dual_head_impact_head_top15.png](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_impact_head_top15.png)

### stage2_dual_head_skill_head_top15

![stage2_dual_head_skill_head_top15](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_head_top15.png)

Файл: [stage2_dual_head_skill_head_top15.png](../../reports/figures/02_stage2_clean_and_skill/stage2_dual_head_skill_head_top15.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `alpha_search.csv`: [artifacts/alpha_search.csv](artifacts/alpha_search.csv)
- `impact_head_feature_importance.csv`: [artifacts/impact_head_feature_importance.csv](artifacts/impact_head_feature_importance.csv)
- `skill_head_feature_importance.csv`: [artifacts/skill_head_feature_importance.csv](artifacts/skill_head_feature_importance.csv)
- `impact_head_top15.csv`: [artifacts/impact_head_top15.csv](artifacts/impact_head_top15.csv)
- `skill_head_top15.csv`: [artifacts/skill_head_top15.csv](artifacts/skill_head_top15.csv)
- `dual_head_test_components.parquet`: [artifacts/dual_head_test_components.parquet](artifacts/dual_head_test_components.parquet)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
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
      "1v2": 0.628015,
      "2v3": 0.5924349999999998,
      "3v4": 0.59862,
      "4v5": 0.58603,
      "5v6": 0.54295,
      "6v7": 0.5765550000000002,
      "7v8": 0.5864900000000001,
      "8v9": 0.555365,
      "9v10": 0.5313100000000001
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
      "TOP": 0.5344022158267173,
      "JUNGLE": 0.5769160809710746,
      "MID": 0.6048247248408087,
      "BOTTOM": 0.6303450531514744,
      "SUPPORT": 0.6373869243442374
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
  "stage": "2C_dual_head_skill_impact",
  "selected_alpha_impact": 0.3,
  "selected_alpha_skill": 0.7,
  "alpha_search": [
    {
      "alpha_impact": 0.3,
      "alpha_skill": 0.7,
      "val_win_roc_auc": 0.6801544,
      "val_win_logloss": 0.6400487492925621,
      "val_win_brier": 0.2250130780126583,
      "val_rank_spearman": 0.5899539918626656,
      "val_adjacent_tier_auc": 0.5748533333333333,
      "val_teammate_corr": 0.6669094220804873,
      "val_score_mean": 56.179067263999194,
      "val_score_std": 9.128135024937988,
      "val_score_min": 30.92716741546731,
      "val_score_max": 78.99208982546696
    },
    {
      "alpha_impact": 0.5,
      "alpha_skill": 0.5,
      "val_win_roc_auc": 0.82692128,
      "val_win_logloss": 0.5126074087304598,
      "val_win_brier": 0.16912319957587854,
      "val_rank_spearman": 0.44801074430736465,
      "val_adjacent_tier_auc": 0.5521777777777778,
      "val_teammate_corr": 0.7491041101744242,
      "val_score_mean": 56.111184487060484,
      "val_score_std": 8.499053562276004,
      "val_score_min": 34.226237886803204,
      "val_score_max": 76.06877139061837
    },
    {
      "alpha_impact": 0.7,
      "alpha_skill": 0.30000000000000004,
      "val_win_roc_auc": 0.9094,
      "val_win_logloss": 0.3769182758443696,
      "val_win_brier": 0.11428537216543709,
      "val_rank_spearman": 0.27511752753561874,
      "val_adjacent_tier_auc": 0.5332688888888889,
      "val_teammate_corr": 0.82449215839823,
      "val_score_mean": 56.04330171012175,
      "val_score_std": 9.136702813965915,
      "val_score_min": 37.05820737698875,
      "val_score_max": 74.06085334393029
    }
  ],
  "impact_head_features": [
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
  "skill_head_features": [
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
    "team_bounties_presence_pct",
    "position"
  ],
  "impact_stats_train_oof_mean_std": [
    0.5004670283813276,
    0.38719618181471444
  ],
  "skill_stats_train_oof_mean_std": [
    5.4194695710390475,
    1.830953922949575
  ],
  "test_score_mean": 56.22829938954022,
  "test_score_std": 9.13868218255365,
  "test_score_min": 30.468290581368564,
  "test_score_max": 78.89264193629316,
  "stability_prediction_source": "out_of_fold_group_kfold",
  "stability_oof_splits": 5
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "02_stage2_clean_and_skill",
  "model_name": "stage2_dual_head_skill_impact",
  "model_type": "dual_head_skill_impact",
  "impact_head": {
    "model": "stage2_residual_deconfounded (LightGBM)",
    "features": [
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
      "team_bounties_presence_pct",
      "position"
    ]
  },
  "combination": {
    "alpha_grid": [
      0.3,
      0.5,
      0.7
    ],
    "selected_alpha_impact": 0.3,
    "selected_alpha_skill": 0.7,
    "selection_metric": "val rank_spearman (tie-break lower |val teammate_corr|)",
    "score_scale": "0..100 centered at ~56 like CPI",
    "win_calibration": "Platt LogisticRegression fitted on train combined score only"
  },
  "stability": {
    "prediction_source": "out_of_fold_group_kfold",
    "oof_n_splits": 5,
    "skill_head_oof": "GroupKFold by match_id",
    "impact_head_oof": "match-grouped OOF"
  }
}
```
