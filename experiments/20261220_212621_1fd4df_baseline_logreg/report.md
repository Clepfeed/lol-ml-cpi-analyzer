# Отчёт об эксперименте: baseline_logreg

> ⚠️ **Данные синтетические (demo).** Положите реальный `player_match.parquet` в `data/` и перезапустите пайплайн, чтобы получить настоящие метрики.

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261220_212621_1fd4df |
| Модель | baseline_logreg |
| Тип модели | logreg |
| Эксперимент | 01_baseline_logreg_lgbm |
| Дата (UTC) | 2026-12-20T21:26:21Z |
| Источник данных | demo_player_match.parquet (SYNTHETIC DEMO) |
| Заметка | Stage 1 baseline: LogisticRegression (C=0.5, class_weight=balanced), auto features minus leaky \| data=demo_player_match.parquet (SYNTHETIC DEMO) — SYNTHETIC DEMO, not real results |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.9951 |
|  | Win LogLoss | `win_logloss` | 0.0836 |
|  | Win Brier | `win_brier` | 0.0231 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.1720 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5130 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.0236 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.0389 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.9414 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### baseline_logreg_score_distribution

![baseline_logreg_score_distribution](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_score_distribution.png)

Файл: [baseline_logreg_score_distribution.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_score_distribution.png)

### baseline_logreg_calibration

![baseline_logreg_calibration](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_calibration.png)

Файл: [baseline_logreg_calibration.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_calibration.png)

### baseline_logreg_split_half

![baseline_logreg_split_half](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_split_half.png)

Файл: [baseline_logreg_split_half.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_split_half.png)

### baseline_logreg_top20_features

![baseline_logreg_top20_features](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_top20_features.png)

Файл: [baseline_logreg_top20_features.png](../../reports/figures/01_baseline_logreg_lgbm/baseline_logreg_top20_features.png)

### timeline_template

![timeline_template](../../reports/figures/01_baseline_logreg_lgbm/timeline_template.png)

Файл: [timeline_template.png](../../reports/figures/01_baseline_logreg_lgbm/timeline_template.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- `validation_metrics.json`: [artifacts/validation_metrics.json](artifacts/validation_metrics.json)
- `feature_importance.csv`: [artifacts/feature_importance.csv](artifacts/feature_importance.csv)
- Конфиг: [config.json](config.json)
- Метрики: [metrics.json](metrics.json)
- Ссылки на графики: [figures.json](figures.json)

## Детали оценки

```json
{
  "n_eval": 2200,
  "eval_seed": 42,
  "win_reason": null,
  "rank": {
    "rank_level": "player",
    "n_rank_rows": 2200,
    "n_rank_players": 817,
    "adjacent_tier_pairs": {
      "1v2": 0.5291975308641975,
      "2v3": 0.4726001177856301,
      "3v4": 0.5378831456980853,
      "4v5": 0.500392143490418,
      "5v6": 0.5184527493937027,
      "6v7": 0.5142078221662997,
      "7v8": 0.5173571154583813,
      "8v9": 0.5262107870115575,
      "9v10": 0.5006038647342995
    },
    "tier_counts": {
      "Iron": 135,
      "Bronze": 240,
      "Silver": 283,
      "Gold": 344,
      "Platinum": 341,
      "Emerald": 289,
      "Diamond": 264,
      "Master": 158,
      "Grandmaster": 92,
      "Challenger": 54
    }
  },
  "stability": {
    "n_players": 129,
    "n_rows": 839
  },
  "stability_summary": {
    "n_players": 140,
    "n_rows": 4224,
    "n_even": 2148,
    "n_odd": 2076,
    "min_matches": 25,
    "min_games_per_player": 26,
    "max_games_per_player": 35
  },
  "stability_reason": null,
  "teammate": {
    "n_pairs": 2200,
    "n_teammates": 4
  },
  "fidelity_reason": "no_teacher_scores",
  "model_family": "logreg",
  "n_features": 50,
  "n_numeric_features": 48,
  "n_categorical_features": 2,
  "train_roc_auc": 0.9970968778696051,
  "val_roc_auc": 0.9966595041322314
}
```

## Конфигурация запуска

```json
{
  "experiment_name": "01_baseline_logreg_lgbm",
  "model_name": "baseline_logreg",
  "model_type": "logreg",
  "features": {
    "target": "win",
    "mode": "auto",
    "include": null,
    "categorical": [
      "position",
      "champion"
    ],
    "extra_exclude": [],
    "scale_numeric": true,
    "one_hot_min_frequency": 30,
    "resolved_columns": [
      "champion",
      "position",
      "queue_id",
      "duration_seconds",
      "kills",
      "deaths",
      "assists",
      "kill_participation_pct",
      "cspm",
      "gpm",
      "team_damage_pct",
      "team_gold_pct",
      "damage_to_champions",
      "damage_to_turrets",
      "damage_taken_pct",
      "damage_self_mitigated",
      "time_ccing_others",
      "gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "support_gold_diff_at_15",
      "jungle_gold_diff_at_15",
      "top_gold_diff_at_15",
      "mid_gold_diff_at_15",
      "bottom_gold_diff_at_15",
      "team_gold_diff_at_15",
      "deaths_at_15",
      "deaths_by_enemy_jungler_at_15",
      "turret_plates_taken",
      "opp_turret_plates_taken",
      "first_death_seconds",
      "first_blood_victim",
      "first_blood_kill",
      "first_blood_assist",
      "gold_unspent_at_death_avg",
      "deaths_before_objective_60s",
      "solo_deaths",
      "isolated_deaths",
      "bounties_given",
      "bounties_collected",
      "team_kill_bounties_total",
      "team_bounties_presence_pct",
      "team_objective_bounties_total",
      "vision_score",
      "wards_cleared",
      "control_wards_bought",
      "first_tower_kill",
      "first_tower_assist",
      "reached_31m",
      "kda"
    ],
    "resolved_numeric": [
      "queue_id",
      "duration_seconds",
      "kills",
      "deaths",
      "assists",
      "kill_participation_pct",
      "cspm",
      "gpm",
      "team_damage_pct",
      "team_gold_pct",
      "damage_to_champions",
      "damage_to_turrets",
      "damage_taken_pct",
      "damage_self_mitigated",
      "time_ccing_others",
      "gold_diff_at_15",
      "cs_diff_at_15",
      "level_diff_at_15",
      "support_gold_diff_at_15",
      "jungle_gold_diff_at_15",
      "top_gold_diff_at_15",
      "mid_gold_diff_at_15",
      "bottom_gold_diff_at_15",
      "team_gold_diff_at_15",
      "deaths_at_15",
      "deaths_by_enemy_jungler_at_15",
      "turret_plates_taken",
      "opp_turret_plates_taken",
      "first_death_seconds",
      "first_blood_victim",
      "first_blood_kill",
      "first_blood_assist",
      "gold_unspent_at_death_avg",
      "deaths_before_objective_60s",
      "solo_deaths",
      "isolated_deaths",
      "bounties_given",
      "bounties_collected",
      "team_kill_bounties_total",
      "team_bounties_presence_pct",
      "team_objective_bounties_total",
      "vision_score",
      "wards_cleared",
      "control_wards_bought",
      "first_tower_kill",
      "first_tower_assist",
      "reached_31m",
      "kda"
    ],
    "resolved_categorical": [
      "champion",
      "position"
    ]
  },
  "model": {
    "C": 0.5,
    "class_weight": "balanced",
    "max_iter": 2000,
    "solver": "lbfgs",
    "random_state": 42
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
      "seed": 42,
      "group_col": "match_id",
      "test_size": 0.2,
      "val_size": 0.25,
      "stratify": true,
      "n_val_folds": 4,
      "method": "stratified_group_kfold",
      "n_rows": 11000,
      "n_groups": 1100,
      "n_train_groups": 660,
      "n_val_groups": 220,
      "n_test_groups": 220,
      "n_train": 6600,
      "n_val": 2200,
      "n_test": 2200
    }
  },
  "stability": {
    "min_matches": 25,
    "cohort_col": "cohort",
    "cohort_value": "stability",
    "time_col": "game_start_timestamp",
    "player_col": "player_id",
    "match_col": "match_id"
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Stage 1 baseline: LogisticRegression (C=0.5, class_weight=balanced), auto features minus leaky",
  "data": {
    "source": "demo_player_match.parquet (SYNTHETIC DEMO)",
    "path": "E:\\Code\\Python\\LoL\\Datataker_dashboard\\ml_lab\\data\\demo_player_match.parquet",
    "rows": 11000,
    "matches": 1100,
    "is_demo": true
  },
  "validation": {
    "n_train": 6600,
    "n_val": 2200,
    "n_test": 2200,
    "train_roc_auc": 0.9970968778696051,
    "val_roc_auc": 0.9966595041322314
  }
}
```
