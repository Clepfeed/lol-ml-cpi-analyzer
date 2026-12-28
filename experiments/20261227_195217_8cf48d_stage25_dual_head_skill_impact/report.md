# Отчёт об эксперименте: stage25_dual_head_skill_impact

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261227_195217_8cf48d |
| Модель | stage25_dual_head_skill_impact |
| Тип модели | dual_head_skill_impact |
| Эксперимент | 02b_stage2_5_20k_and_ebm |
| Дата (UTC) | 2026-12-27T19:52:17Z |
| Источник данных | player_match.parquet |
| Dataset tag | snap_20k |
| n_train_matches | 14497 |
| n_train_rows | 144970 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Stage 2.5C early-clean dual-head Skill+Impact: alpha_impact=0.5 Pareto-selected on val (AUC>=0.78, max rank_rho, min \|within-tier mate corr\|) \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.7866 |
|  | Win LogLoss | `win_logloss` | 0.5582 |
|  | Win Brier | `win_brier` | 0.1887 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.5114 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5601 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.8984 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.8947 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.8744 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.8733 |
|  | Within-player score std | `within_player_score_std` | 6.7353 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | 0.8566 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.8372 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -1.8720 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.7351 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.6036 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### stage25_dual_head_skill_impact_score_distribution

![stage25_dual_head_skill_impact_score_distribution](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_impact_score_distribution.png)

Файл: [stage25_dual_head_skill_impact_score_distribution.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_impact_score_distribution.png)

### stage25_dual_head_skill_impact_calibration

![stage25_dual_head_skill_impact_calibration](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_impact_calibration.png)

Файл: [stage25_dual_head_skill_impact_calibration.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_impact_calibration.png)

### stage25_dual_head_skill_impact_split_half

![stage25_dual_head_skill_impact_split_half](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_impact_split_half.png)

Файл: [stage25_dual_head_skill_impact_split_half.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_impact_split_half.png)

### stage25_dual_head_impact_head_top15

![stage25_dual_head_impact_head_top15](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_impact_head_top15.png)

Файл: [stage25_dual_head_impact_head_top15.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_impact_head_top15.png)

### stage25_dual_head_skill_head_top15

![stage25_dual_head_skill_head_top15](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_head_top15.png)

Файл: [stage25_dual_head_skill_head_top15.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_dual_head_skill_head_top15.png)

### stage25_impact_head_treeshap_top15

![stage25_impact_head_treeshap_top15](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_impact_head_treeshap_top15.png)

Файл: [stage25_impact_head_treeshap_top15.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_impact_head_treeshap_top15.png)

### stage25_skill_head_treeshap_top15

![stage25_skill_head_treeshap_top15](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_skill_head_treeshap_top15.png)

Файл: [stage25_skill_head_treeshap_top15.png](../../reports/figures/02b_stage2_5_20k_and_ebm/stage25_skill_head_treeshap_top15.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `alpha_search.csv`: [artifacts/alpha_search.csv](artifacts/alpha_search.csv)
- `impact_head_feature_importance.csv`: [artifacts/impact_head_feature_importance.csv](artifacts/impact_head_feature_importance.csv)
- `skill_head_feature_importance.csv`: [artifacts/skill_head_feature_importance.csv](artifacts/skill_head_feature_importance.csv)
- `impact_head_top15.csv`: [artifacts/impact_head_top15.csv](artifacts/impact_head_top15.csv)
- `skill_head_top15.csv`: [artifacts/skill_head_top15.csv](artifacts/skill_head_top15.csv)
- `impact_head_tree_shap_importance.csv`: [artifacts/impact_head_tree_shap_importance.csv](artifacts/impact_head_tree_shap_importance.csv)
- `skill_head_tree_shap_importance.csv`: [artifacts/skill_head_tree_shap_importance.csv](artifacts/skill_head_tree_shap_importance.csv)
- `impact_head_treeshap_top15.csv`: [artifacts/impact_head_treeshap_top15.csv](artifacts/impact_head_treeshap_top15.csv)
- `skill_head_treeshap_top15.csv`: [artifacts/skill_head_treeshap_top15.csv](artifacts/skill_head_treeshap_top15.csv)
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
      "1v2": 0.58675,
      "2v3": 0.577205,
      "3v4": 0.57648,
      "4v5": 0.566505,
      "5v6": 0.536115,
      "6v7": 0.564815,
      "7v8": 0.56454,
      "8v9": 0.55578,
      "9v10": 0.512915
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
      "TOP": 0.4715435010095574,
      "JUNGLE": 0.5023054873171008,
      "MID": 0.5122973625176794,
      "BOTTOM": 0.5202711803754554,
      "SUPPORT": 0.550411881601312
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
  "player_rank_spearman": 0.8949993026173918,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.8432049548198204,
      "JUNGLE": 0.8445703156741333,
      "BOTTOM": 0.9543798836992173,
      "SUPPORT": 0.9000965904726287,
      "TOP": 0.8943465343731678
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.8910601318019218,
    "role_stratified_mean": 0.8873196558077934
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
  "stage": "2.5C_dual_head_skill_impact",
  "selected_alpha_impact": 0.5,
  "selected_alpha_skill": 0.5,
  "alpha_selection_criterion": "max val_rank_spearman among alpha with val_win_roc_auc >= 0.78 (tie-break min |val within_tier_teammate_corr|)",
  "alpha_selection_pareto_feasible": true,
  "alpha_search": [
    {
      "alpha_impact": 0.2,
      "alpha_skill": 0.8,
      "val_win_roc_auc": 0.6019648,
      "val_win_logloss": 0.6762655923745241,
      "val_win_brier": 0.2417719559412287,
      "val_rank_spearman": 0.7000734783052762,
      "val_adjacent_tier_auc": 0.5964577777777778,
      "val_teammate_corr": 0.7146680454368458,
      "val_within_tier_teammate_corr": 0.28774509523523834,
      "val_score_mean": 56.41690932888525,
      "val_score_std": 9.951963748117738,
      "val_score_min": 30.476138967646865,
      "val_score_max": 81.48507837386863
    },
    {
      "alpha_impact": 0.3,
      "alpha_skill": 0.7,
      "val_win_roc_auc": 0.6643321600000001,
      "val_win_logloss": 0.6486905216364842,
      "val_win_brier": 0.22900638321532843,
      "val_rank_spearman": 0.6666952647790648,
      "val_adjacent_tier_auc": 0.5882622222222222,
      "val_teammate_corr": 0.723257204077441,
      "val_within_tier_teammate_corr": 0.40555067335334793,
      "val_score_mean": 56.3565234054603,
      "val_score_std": 9.212064030819516,
      "val_score_min": 31.8138667456954,
      "val_score_max": 80.44800772235322
    },
    {
      "alpha_impact": 0.4,
      "alpha_skill": 0.6,
      "val_win_roc_auc": 0.7327041599999999,
      "val_win_logloss": 0.6026917985850585,
      "val_win_brier": 0.20864849014217426,
      "val_rank_spearman": 0.6052683646180379,
      "val_adjacent_tier_auc": 0.5743777777777779,
      "val_teammate_corr": 0.7352249764971532,
      "val_within_tier_teammate_corr": 0.5304220843876551,
      "val_score_mean": 56.29613748203537,
      "val_score_std": 8.739282535298676,
      "val_score_min": 33.09571675721632,
      "val_score_max": 79.41093707083782
    },
    {
      "alpha_impact": 0.45,
      "alpha_skill": 0.55,
      "val_win_roc_auc": 0.7676796799999999,
      "val_win_logloss": 0.5727827755093212,
      "val_win_brier": 0.19564874357122466,
      "val_rank_spearman": 0.561920761445729,
      "val_adjacent_tier_auc": 0.5662155555555555,
      "val_teammate_corr": 0.7420187741005981,
      "val_within_tier_teammate_corr": 0.5854998117334352,
      "val_score_mean": 56.2659445203229,
      "val_score_std": 8.617782478174194,
      "val_score_min": 33.73664176297678,
      "val_score_max": 78.89240174508012
    },
    {
      "alpha_impact": 0.5,
      "alpha_skill": 0.5,
      "val_win_roc_auc": 0.80131984,
      "val_win_logloss": 0.5395432416733718,
      "val_win_brier": 0.1812590868841286,
      "val_rank_spearman": 0.5109769735874712,
      "val_adjacent_tier_auc": 0.5588066666666668,
      "val_teammate_corr": 0.7489056541582496,
      "val_within_tier_teammate_corr": 0.6327486054912493,
      "val_score_mean": 56.235751558610424,
      "val_score_std": 8.57790120107611,
      "val_score_min": 34.37756676873725,
      "val_score_max": 78.37386641932241
    },
    {
      "alpha_impact": 0.6,
      "alpha_skill": 0.4,
      "val_win_roc_auc": 0.85619424,
      "val_win_logloss": 0.47185864998380866,
      "val_win_brier": 0.15239104862142105,
      "val_rank_spearman": 0.39795787448839814,
      "val_adjacent_tier_auc": 0.54566,
      "val_teammate_corr": 0.761437474397894
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "02b_stage2_5_20k_and_ebm",
  "model_name": "stage25_dual_head_skill_impact",
  "model_type": "dual_head_skill_impact",
  "impact_head": {
    "model": "stage25_residual_deconfounded (LightGBM, early-clean)",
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
    ]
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
    "score_scale": "0..100 centered at ~56 like CPI",
    "win_calibration": "Platt LogisticRegression fitted on train combined score only"
  },
  "feature_regime": "clean_individual_early",
  "stability": {
    "prediction_source": "out_of_fold_group_kfold",
    "oof_n_splits": 5,
    "skill_head_oof": "GroupKFold by match_id",
    "impact_head_oof": "match-grouped OOF"
  }
}
```
