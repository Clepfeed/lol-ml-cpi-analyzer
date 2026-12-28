# Отчёт об эксперименте: benchmark_0_cpi_heuristic

## Метаданные

| Поле | Значение |
|---|---|
| Run ID | 20261228_171150_0bc1bf |
| Модель | benchmark_0_cpi_heuristic |
| Тип модели | heuristic_benchmark |
| Эксперимент | 00_cpi_benchmark |
| Дата (UTC) | 2026-12-28T17:11:50Z |
| Источник данных | player_match.parquet |
| Dataset tag | full |
| n_train_matches | 14497 |
| n_train_rows | 144970 |
| n_val_matches | 500 |
| n_test_matches | 1000 |
| n_stability_players | 151 |
| Заметка | Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only \| data=player_match.parquet |

## Метрики Validation Harness

| Группа | Метрика | Код | Значение |
|---|---|---|---|
| 1. Win / калибровка (test) | Win ROC-AUC | `win_roc_auc` | 0.7698 |
|  | Win LogLoss | `win_logloss` | 0.5742 |
|  | Win Brier | `win_brier` | 0.1954 |
| 2. Rank Discrimination (test) | Rank Spearman ρ | `rank_spearman` | 0.1476 |
|  | Adjacent-tier AUC | `adjacent_tier_auc` | 0.5157 |
| 3. Split-Half Stability | Split-Half Pearson r | `split_half_r` | 0.5714 |
|  | Split-Half Spearman ρ | `split_half_spearman` | 0.5636 |
| 3b. Within-player / on-role diagnostics (stability) | Within-player win ROC-AUC | `within_player_win_auc` | 0.7873 |
|  | Within-player on-role win ROC-AUC | `within_player_on_role_win_auc` | 0.7904 |
|  | Within-player score std | `within_player_score_std` | 15.5430 |
|  | On-role Split-Half Pearson r | `on_role_split_half_r` | 0.5023 |
|  | On-role Split-Half Spearman ρ | `on_role_split_half_spearman` | 0.5096 |
|  | Autofill rate (%) | `autofill_rate_pct` | 24.9824 |
|  | Autofill score delta (off-role − main-role) | `autofill_score_delta` | -2.8537 |
| 4. Teammate Independence | Teammate corr (≈0 honest) | `teammate_corr` | 0.3650 |
|  | Within-tier teammate corr (≈0 honest) | `within_tier_teammate_corr` | 0.3419 |
| 5. Teacher Fidelity (Student) | Teacher fidelity R² | `teacher_fidelity_r2` | — |
|  | Teacher fidelity Spearman ρ | `teacher_fidelity_spearman` | — |

## Графики

### benchmark_0_cpi_heuristic_score_distribution

![benchmark_0_cpi_heuristic_score_distribution](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_score_distribution.png)

Файл: [benchmark_0_cpi_heuristic_score_distribution.png](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_score_distribution.png)

### benchmark_0_cpi_heuristic_calibration

![benchmark_0_cpi_heuristic_calibration](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_calibration.png)

Файл: [benchmark_0_cpi_heuristic_calibration.png](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_calibration.png)

### benchmark_0_cpi_heuristic_split_half

![benchmark_0_cpi_heuristic_split_half](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_split_half.png)

Файл: [benchmark_0_cpi_heuristic_split_half.png](../../reports/figures/00_cpi_benchmark/benchmark_0_cpi_heuristic_split_half.png)

### timeline_template

![timeline_template](../../reports/figures/00_cpi_benchmark/timeline_template.png)

Файл: [timeline_template.png](../../reports/figures/00_cpi_benchmark/timeline_template.png)

## Артефакты

- Модель (веса): [model.joblib](model.joblib)
- `predictions_test.parquet`: [artifacts/predictions_test.parquet](artifacts/predictions_test.parquet)
- `cpi_scores_all.parquet`: [artifacts/cpi_scores_all.parquet](artifacts/cpi_scores_all.parquet)
- `split_summary.json`: [artifacts/split_summary.json](artifacts/split_summary.json)
- `calibration.json`: [artifacts/calibration.json](artifacts/calibration.json)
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
      "1v2": 0.523615,
      "2v3": 0.5142775,
      "3v4": 0.5075125,
      "4v5": 0.5374825,
      "5v6": 0.5042825,
      "6v7": 0.5204125,
      "7v8": 0.5070224999999999,
      "8v9": 0.5300175,
      "9v10": 0.4967325000000001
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
      "TOP": 0.07253121550994503,
      "JUNGLE": 0.1694103598395658,
      "MID": 0.14280633006805304,
      "BOTTOM": 0.13161456756152418,
      "SUPPORT": 0.2216457597420033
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
  "player_rank_spearman": 0.5836440877025809,
  "player_rank_spearman_details": {
    "n_players": 151,
    "n_rows": 4259,
    "rank_col": "player_rank",
    "reason": null,
    "rank_alignment": "row_index_labels",
    "role_col": "position",
    "by_role": {
      "MID": 0.4178525189068996,
      "JUNGLE": 0.7498711416837228,
      "BOTTOM": 0.8250993450600452,
      "SUPPORT": 0.7661040786865435,
      "TOP": 0.6842812389930513
    },
    "by_role_n_players": {
      "MID": 45,
      "JUNGLE": 31,
      "BOTTOM": 23,
      "SUPPORT": 20,
      "TOP": 32
    },
    "role_adjusted": 0.6272229634729454,
    "role_stratified_mean": 0.6886416646660525
  },
  "player_rank_spearman_by_role": {
    "MID": 0.4178525189068996,
    "JUNGLE": 0.7498711416837228,
    "BOTTOM": 0.8250993450600452,
    "SUPPORT": 0.7661040786865435,
    "TOP": 0.6842812389930513
  },
  "player_rank_spearman_role_adjusted": 0.6272229634729454,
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
      "within_player_win_auc": 0.7873020270833802,
      "within_player_on_role_win_auc": 0.7903524427519653,
      "within_player_score_std": 15.542996935131434,
      "on_role_split_half_r": 0.5023253361617963,
      "on_role_split_half_spearman": 0.5095770539620805,
      "autofill_rate_pct": 24.98239023244893,
      "autofill_score_delta": -2.8537378457439115
    },
    "within_player_win_auc": {
      "mean": 0.7873020270833802,
      "median": 0.7870370370370371,
      "n_players": 151,
      "n_players_for_within_auc": 151,
      "on_role_mean": 0.7903524427519653,
      "on_role_median": 0.7874999999999999,
      "on_role_n_players": 145,
      "reason": null
    },
    "within_player_score_std": {
      "mean": 15.542996935131434,
      "median": 15.493319026060501,
      "overall_std": 16.77342451976391,
      "ratio_mean_to_overall": 0.926644223236425,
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
      "autofill_score_delta": -2.8537378457439115,
      "autofill_score_delta_median": -4.123214285714294,
      "n_players_with_both": 134,
      "n_rows_on_role": 3195,
      "n_rows_off_role": 1064,
      "reason": null
    },
    "on_role_split_half": {
      "r": 0.5023253361617963,
      "spearman": 0.5095770539620805,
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
      "win_roc_auc": 0.7707055937589773,
      "win_logloss": 0.5733508776538527,
      "win_brier": 0.1950553693685895,
      "rank_spearman": 0.1458996839165465,
      "adjacent_tier_auc": 0.5160861036620149,
      "teammate_corr": 0.36540792788170773,
      "within_tier_teammate_corr": 0.34266078843817926
    },
    "rank": {
      "rank_level": "player_role",
      "n_rank_rows": 9440,
      "n_rank_players": 7635,
      "adjacent_tier_pairs": {
        "1v2": 0.5251311303435615,
        "2v3": 0.5138755433539236,
        "3v4": 0.509426091825308,
        "4v5": 0.5372626153011395,
        "5v6": 0.5027551546391752,
        "6v7": 0.5213947368421052,
        "7v8": 0.5040423223005969,
        "8v9": 0.5329734129137276,
        "9v10": 0.49791392543859647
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
        "G
...
```

## Конфигурация запуска

```json
{
  "experiment_name": "00_cpi_benchmark",
  "model_name": "benchmark_0_cpi_heuristic",
  "model_type": "heuristic_benchmark",
  "split": {
    "group_col": "match_id",
    "target_col": "win",
    "test_size": 0.2,
    "val_size": 0.25,
    "seed": 42,
    "stratify": true,
    "rank_col": "player_rank",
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
  "calibration": {
    "method": "platt",
    "C": 1.0,
    "fitted": {
      "method": "platt_logistic_regression",
      "C": 1.0,
      "fitted_on": "train",
      "fitted": true,
      "coef": 0.07012365071196647,
      "intercept": -3.5698336847371483,
      "n_train_rows": 144970
    }
  },
  "stability": {
    "min_matches": 20,
    "cohort_col": "cohort",
    "cohort_value": "stability",
    "time_col": "game_start_timestamp",
    "player_col": "player_id",
    "match_col": "match_id",
    "prediction_source": "deterministic_heuristic_full_cohort",
    "pinned_matches": 3408
  },
  "teammate": {
    "n_teammates": 4,
    "seed": 42
  },
  "note": "Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only",
  "data": {
    "source": "player_match.parquet",
    "path": "E:\\Code\\Portfolio\\lol-ml-cpi-analyzer\\data\\player_match.parquet",
    "rows": 199970,
    "matches": 19997,
    "is_demo": false
  }
}
```
