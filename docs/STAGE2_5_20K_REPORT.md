# Stage 2.5 на полном 20k-датасете: EBM, TreeSHAP, ранний чистый режим и Data Scaling

**Дата:** 27.12.2026
**Репозиторий:** `E:\Code\Portfolio\lol-ml-cpi-analyzer`
**Данные:** `data/player_match.parquet` — **199 970 строк / 19 997 матчей**
(10 игроков на матч; когорты `stratified/general` — 15 997 матчей / 159 970 строк,
`stability` — 4 000 матчей / 40 000 строк; 10 тиров; все роли валидны).
**Экзамен:** `configs/pinned_eval_ids.json`.
- `test_match_ids`: **1 000 матчей — 100 % неизменны** (SHA-256 блока
  `be578f22…c933cbe`).
- `val_match_ids`: **500 матчей — 100 % неизменны** (SHA-256 блока
  `442313b4…f805fa`).
- `stability_match_ids`: обновлён флагом
  `python -m src.splits --refresh-stability-pin` **только этот блок**:
  было 848 матчей (34 игрока) → стало **3 408 матчей / 151 игрок** со
  `>= 20` играми в когорте `stability` (файл `configs/pinned_eval_ids.json`,
  SHA-256 `ed8a262235083f5b1fd7fda845ba6b45ac7678d6643a0c8633a93e28f6cfcff0`).
- Сплит: **train 14 497 матчей / 144 970 строк**, val 500 / 5 000,
  test 1 000 / 10 000, pinned stability 3 408 матчей / 34 080 строк
  (в Split-Half входят 151 игрок / 4 259 строк).
- **Изоляция когорты `stability`:** все 4 000 матчей когорты исключены из
  `train`; 592 матча игроков с `< 20` играми не входят в pinned stability
  exam, но хранятся в `excluded_stability_idx` и **не попадают в train**.
  `train` состоит строго из `stratified` (`general`) матчей; строк с
  `UNKNOWN`/невалидной ролью — **0**. Пересечений train↔stability — **0**.
- Матчи с `had_afk_teammate == True` (1 187 матчей: 936 general / 251 stability)
  в train не вырезались (опциональная чистка в ТЗ); признак не входит в `X`.

---

## 1. Что изменено в коде

| Файл | Изменения |
|---|---|
| `src/splits.py` | `PinnedSplit.excluded_stability_idx`; `make_pinned_splits(..., refresh_stability_pin=False)`; весь `stability`-кохорт исключён из train; CLI `--refresh-stability-pin`; `assert_pinned_disjoint` проверяет excluded-часть и полноту покрытия. |
| `src/evaluator.py` | Новая метрика `within_tier_teammate_corr` (tier-demeaning скора до leave-self-out корреляции с 4 тиммейтами; старый `teammate_corr` сохранён). В `details` добавлен `player_rank_spearman` (Spearman среднего скора игрока на stability `>=20` игр vs `tier_numeric`) + `player_rank_spearman_details`. |
| `src/features.py` | Убраны `has_team_bounties` и `missingindicator_team_bounties_presence_pct`; `team_bounties_presence_pct` импутируется нейтральным `50.0`. Добавлены 19 новых очищенных признаков (lane/process/early) и режим `clean_individual_early` (`EARLY_CLEAN_EXCLUDE = {turret_dpm, bounties_given, bounties_collected, team_bounties_presence_pct}`). Новые признаки также в `SKILL_HEAD_*`. |
| `src/deconfound.py` | `my_lane_support_balance_15_pct` добавлен в конфаундеры `OOFResidualizer` (`DEFAULT_DECONFOUNDER_NUMERIC`). В Double ML добавлены treatments `hoarding_1400g_minutes_pct` и `my_lane_support_balance_15_pct`; подвыборка `team_bounties_presence_pct` использует внутренний `_team_bounties_present`. |
| `02b_stage2_5_20k_and_ebm.py` | Полный Stage 2.5 прогон на 20k: 2A clean vs early-clean (LogReg/LGBM), 2B residual-xG (early-clean), 2C Dual-Head с Парето-подбором alpha (`val_win_roc_auc >= 0.78`), EBM (классификатор + регрессор Skill), TreeSHAP для Impact и Skill голов, Double ML на 144 970 строках. |
| `run_scaling_study.py` | Добавлены Stage 2.5 early-clean LogReg/LightGBM в scaling-шаги (`--skip-stage25` отключает), обновлены records/model_family. |
| `src/plotting.py` | `plot_scaling_curves` расширен до 2×3 панелей (добавлены `adjacent_tier_auc` и `within_tier_teammate_corr`), отдельные кривые/цвета для Stage 2.5 early-clean моделей. |
| `requirements.txt` | `interpret>=0.7`, `shap>=0.44` (установлены `interpret 0.7.8`, `shap 0.51.0`). |
| `tests/` | Новые тесты: `within_tier_teammate_corr`, `player_rank_spearman` в details, ранний режим и новые признаки, изоляция всей когорты `stability` от train, `--refresh-stability-pin` без изменения test/val. |

### Новые очищенные признаки (19)

`my_lane_support_balance_15_pct` (0 для JG/SUP), `sup_roam_presence_15_pct`,
`jg_lane_pressure_15_pct`, `ally_jg_my_lane_presence_15_pct`,
`enemy_jg_my_lane_presence_15_pct`, `ally_sup_my_lane_presence_15_pct`,
`enemy_sup_my_lane_presence_15_pct`, `lane_minions_first_10m`,
`jungle_cs_first_10m`, `max_cs_adv_lane_opp`, `effective_heal_and_shielding`
(нормирован в минуту), `save_ally_from_death` (на 30 минут),
`control_ward_river_enemy_half_pct`, `dodge_skillshots_small_window`,
`land_skillshots_early`, `hoarding_1400g_minutes_pct`, `dead_time_pct`,
`first_dragon_presence`, `first_voidgrubs_presence`.

Итог: `clean_individual` — **53 признака** (52 numeric + `position`),
ранний `clean_individual_early` — **49** (48 numeric + `position`),
`SKILL_HEAD_FEATURES` — **28** (27 numeric + `position`).

---

## 2. Результаты Stage 2.5 на 20k (test = 1 000 матчей / 10 000 строк)

| Модель | Win ROC-AUC | LogLoss | Brier | Rank ρ | Adj-Tier AUC | Split-Half r | Split-Half ρ | Teammate corr | **Within-tier mate corr** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark #0 CPI (20k test) | 0.7698 | 0.5742 | 0.1954 | 0.1476 | 0.5157 | 0.5714 | 0.5636 | 0.3650 | 0.3419 |
| Stage 1 leaky LogReg (20k scaling all) | 0.9900 | 0.1280 | 0.0378 | 0.0493 | 0.5062 | 0.1729 | 0.2120 | 0.9616 | 0.9615 |
| Stage 1 leaky LightGBM (20k scaling all) | 0.9904 | 0.1312 | 0.0392 | 0.0230 | 0.5031 | 0.1364 | 0.1903 | 0.9732 | 0.9732 |
| 2A clean LogReg (`stage25_clean_logreg`) | 0.9363 | 0.3225 | 0.0980 | -0.0059 | 0.5002 | 0.1244 | 0.1577 | 0.8377 | 0.8377 |
| 2A clean LGBM (`stage25_clean_lgbm`) | 0.9547 | 0.2752 | 0.0852 | 0.0005 | 0.5007 | 0.1049 | 0.1363 | 0.8859 | 0.8859 |
| 2A early-clean LogReg (`stage25_early_logreg`) | 0.9315 | 0.3343 | 0.1025 | -0.0098 | 0.5000 | 0.1163 | 0.1395 | 0.8172 | 0.8171 |
| 2A early-clean LGBM (`stage25_early_lgbm`) | 0.9446 | 0.3029 | 0.0947 | -0.0039 | 0.5003 | 0.1191 | 0.1426 | 0.8393 | 0.8393 |
| EBM (`stage25_clean_ebm`, early-clean) | 0.9388 | 0.3165 | 0.0987 | -0.0093 | 0.5001 | 0.0770 | 0.1172 | 0.8272 | 0.8272 |
| **2B Residual xG** (`stage25_residual_deconfounded`) | 0.9048 | 0.3906 | 0.1244 | 0.0218 | 0.5032 | 0.1575 | 0.1838 | 0.7629 | 0.7625 |
| **2C Dual-Head Skill+Impact** (`stage25_dual_head_skill_impact`) | 0.7866 | 0.5582 | 0.1887 | **0.5114** | **0.5601** | **0.8984** | **0.8947** | 0.7351 | 0.6036 |

`teacher_fidelity_*` пусто (Student не используется).

### 2.1. Clean vs early-clean и `within_tier_teammate_corr`

- Удаление `has_team_bounties`/missing-indicator и нейтральная импутация
  `team_bounties_presence_pct=50.0` убрали бинарный маркер проигрывающей команды.
- Удаление `turret_dpm` + итоговых `bounties_*` (`early-clean`) снизило
  win-AUC честных 2A-моделей: LogReg 0.9363→0.9315, LGBM 0.9547→0.9446;
  `within_tier_teammate_corr` 0.8377→0.8171 / 0.8859→0.8393.
  Обе версии (с late-признаками и без) залогированы в лидерборде.
- **Skill Head** (`tier_numeric` target) показывает честное падение
  `within_tier_teammate_corr` **0.7026 → 0.1276 (< 0.25)** после вычитания
  среднего скора по `tier_label` (test): именно общий тир матча создавал
  большую часть сырой teammate-корреляции.
- **Impact Head** (win target) после tier-demeaning остаётся **0.7625**:
  это не тир-эффект, а общий исход матча у всех 5 тиммейтов (win-сигнал
  по построению разделяется командой). Поэтому у **Dual-Head** (alpha=0.5)
  `within_tier_teammate_corr = 0.6036` при `rank_spearman = 0.5114` и
  `split_half_r = 0.8984`. Ниже 0.25 выходит именно Skill Head (0.1276),
  а не win-предиктивный Impact/Dual-Head — это осознанный компромисс,
  зафиксированный в `head_diagnostics` в `reports/stage2_5_summary.json`.

### 2.2. `player_rank_spearman` на stability (151 игрок / 4 259 строк, `>= 20` игр)

> **Поправка Stage 2.6 (28.12.2026):** числа ниже были посчитаны с багом
> выравнивания в `compute_player_rank_spearman` (`row_pos` подвыборки вместо
> `row_index` полного фрейма). После исправления корректные значения:
> `stage25_clean_logreg` 0.1476, `clean_lgbm` 0.1862, `early_logreg` 0.0958,
> `early_lgbm` 0.1346, `residual_deconfounded` 0.2097, `clean_ebm` 0.1111,
> **`dual_head_skill_impact` 0.8950** (role-adjusted 0.8911). Подробности —
> `docs/STAGE2_6_REPORT.md`. История/диагностика сохранены ниже.

Старая (ошибочная) таблица для истории:

| Модель | `player_rank_spearman` (было, баг) |
|---|---:|
| `stage25_clean_logreg` | -0.0471 |
| `stage25_clean_lgbm` | -0.0184 |
| `stage25_early_logreg` | -0.0220 |
| `stage25_early_lgbm` | 0.0029 |
| `stage25_residual_deconfounded` | 0.0047 |
| `stage25_clean_ebm` | 0.0088 |
| **`stage25_dual_head_skill_impact`** | **0.0736** |

Значения в старой таблице были артефактом выравнивания, а не шумом Skill Head;
после исправления ранжирование по тиру на stability-когорте сильное (0.8950 у
Dual-Head).

### 2.3. Парето-подбор `alpha` в 2C на val (500 матчей)

Критерий: среди `alpha ∈ {0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7}` с
`val_win_roc_auc >= 0.78` выбрать максимум `val_rank_spearman`,
tie-break — минимум `|val_within_tier_teammate_corr|`.

| alpha_impact | alpha_skill | val Win AUC | val LogLoss | val Brier | val Rank ρ | val Adj-AUC | val Teammate corr | val Within-tier corr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.80 | 0.6020 | 0.6763 | 0.2418 | 0.7001 | 0.5965 | 0.7147 | 0.2877 |
| 0.30 | 0.70 | 0.6643 | 0.6487 | 0.2290 | 0.6667 | 0.5883 | 0.7233 | 0.4056 |
| 0.40 | 0.60 | 0.7327 | 0.6027 | 0.2086 | 0.6053 | 0.5744 | 0.7352 | 0.5304 |
| 0.45 | 0.55 | 0.7677 | 0.5728 | 0.1956 | 0.5619 | 0.5662 | 0.7420 | 0.5855 |
| **0.50 (выбран)** | **0.50** | **0.8013** | 0.5395 | 0.1813 | 0.5110 | 0.5588 | 0.7489 | 0.6327 |
| 0.60 | 0.40 | 0.8562 | 0.4719 | 0.1524 | 0.3980 | 0.5457 | 0.7614 | 0.7024 |
| 0.70 | 0.30 | 0.8881 | 0.4189 | 0.1317 | 0.2986 | 0.5340 | 0.7705 | 0.7437 |

Порог `>= 0.78` проходит один `alpha = 0.50` (0.8013); он и выбран.
На test: Win AUC 0.7866, rank ρ 0.5114, split_half_r 0.8984,
within-tier corr 0.6036; шкала 0..100 со средним ~56 и Platt-калибровкой
только на train.

---

## 3. Residual xG декофаундинг (2B) на 20k (train 144 970 строк / 14 497 матчей)

`OOFResidualizer`, 5-fold GroupKFold по `match_id`; конфаундеры
`[position, allies_gd15, allies_kills_15, duration_seconds,
my_lane_support_balance_15_pct]` (новый конфаундер выделен).

| Target | raw mean | raw std | resid std | OOF R² |
|---|---:|---:|---:|---:|
| `dpm` | 749.74 | 359.53 | 293.65 | 0.3329 |
| `dgr` | 0.9773 | 0.2958 | 0.2515 | 0.2772 |
| `cspm` | 5.8317 | 2.6430 | 1.2588 | 0.7732 |
| `kill_participation_pct` | 45.597 | 15.882 | 13.708 | 0.2550 |
| `deaths_per_30m` | 6.552 | 3.219 | 2.899 | 0.1889 |
| `gold_diff_at_15` | 0.000 | 1517.32 | 1429.30 | 0.1127 |
| `plates_diff` | 0.000 | 9.192 | 8.219 | 0.2005 |

2B на early-clean: Win AUC 0.9048, LogLoss 0.3906, Brier 0.1244,
Split-Half r 0.1575, teammate_corr 0.7629, within-tier 0.7625.

---

## 4. EBM и TreeSHAP интерпретируемость

- **EBM (`interpret 0.7.8`)** установлен и обучён:
  - `ExplainableBoostingClassifier` на early-clean признаках:
    Win AUC **0.9388**, LogLoss 0.3165, Brier 0.0987, Split-Half r 0.0770,
    teammate_corr 0.8272, within-tier 0.8272.
  - `ExplainableBoostingRegressor` на `SKILL_HEAD_FEATURES` (target
    `tier_numeric`): корреляция предсказания с тиром на test **0.7157**.
  - Топ-5 EBM classifier term importance: `deaths_per_30m` (2.56),
    `plates_diff` (1.54), `dpm` (1.24), `dead_time_pct` (0.95),
    `deaths_at_15` (0.95).
  - Топ-5 EBM skill regressor: `cspm` (1.32), `lane_minions_first_10m` (0.85),
    `max_cs_adv_lane_opp` (0.68), `wards_cleared_per_m` (0.62),
    `deaths_per_30m` (0.59).
- **TreeSHAP (`shap 0.51.0`)** для голов Dual-Head (mean |SHAP| на test):

| # | Impact Head (2B) | mean \|SHAP\| | Skill Head | mean \|SHAP\| |
|---:|---|---:|---|---:|
| 1 | `resid_plates_diff` | 0.8950 | `cspm` | 0.9838 |
| 2 | `deaths_before_obj_per_30m` | 0.7653 | `wards_cleared_per_m` | 0.5684 |
| 3 | `dead_time_pct` | 0.6412 | `max_cs_adv_lane_opp` | 0.4924 |
| 4 | `resid_gold_diff_at_15` | 0.4754 | `lane_minions_first_10m` | 0.3898 |
| 5 | `assists_at_15` | 0.2812 | `gold_unspent_at_death_avg` | 0.2681 |
| 6 | `resid_dpm` | 0.2773 | `control_wards_per_m` | 0.2644 |
| 7 | `resid_deaths_per_30m` | 0.2686 | `deaths_per_30m` | 0.2019 |
| 8 | `kills_at_15` | 0.2363 | `jungle_cs_first_10m` | 0.1958 |
| 9 | `opp_kills_on_teammates_at_15` | 0.2116 | `wards_placed_per_m` | 0.1957 |
| 10 | `resid_kill_participation_pct` | 0.1904 | `level_6_seconds` | 0.1764 |

Графики: `reports/figures/02b_stage2_5_20k_and_ebm/stage25_*_treeshap_top15.png`,
`stage25_dual_head_*_top15.png`, `stage25_clean_ebm_top20_features.png`.
Артефакты в `experiments/<run_id>/artifacts/`: `impact_head_tree_shap_importance.csv`,
`skill_head_tree_shap_importance.csv`, `ebm_feature_importance.csv`.

---

## 5. Double ML каузальный аудит (144 970 строк / 14 497 матчей)

Robinson partialling-out, 5-fold GroupKFold по `match_id`, LightGBM
`E[Y|W]`/`E[T|W]`, `Y=win`; `W = [position, allies_gd15, allies_kills_15,
gold_diff_at_15, duration_seconds]`. Таблица:
`reports/stage2_5_causal_effects.csv`, график:
`reports/figures/02b_stage2_5_20k_and_ebm/stage2_5_causal_effects.png`.

| Фактор T | Единица | Подвыборка | N строк / матчей | ATE (п.п.) | SE (п.п.) | 95% CI |
|---|---|---|---:|---:|---:|---:|
| `deaths_before_obj_per_30m` | +1 смерть до объекта / 30m | all_train | 144 970 / 14 497 | **-11.28** | 0.093 | [-11.46; -11.10] |
| `isolated_deaths_per_30m` | +1 изолированная смерть / 30m | all_train | 144 970 / 14 497 | **-2.04** | 0.060 | [-2.16; -1.92] |
| `gold_unspent_at_death_avg` | +1000g неистраченного золота на смерть | all_train | 144 970 / 14 497 | **+7.57** | 0.339 | [+6.91; +8.24] |
| `team_bounties_presence_pct` | +10pp участия в командных баунти | `has_team_bounties == True` | 120 380 / 14 475 | **-1.02** | 0.036 | [-1.09; -0.94] |
| `hoarding_1400g_minutes_pct` | +10pp минут с >=1400g на руках | all_train | 144 970 / 14 497 | **+5.48** | 0.142 | [+5.20; +5.76] |
| `my_lane_support_balance_15_pct` | +10pp баланса поддержки линии (ally - enemy) | all_train | 144 970 / 14 497 | +0.08 | 0.067 | [-0.05; +0.22] |

**Сравнение знака:** новый `hoarding_1400g_minutes_pct` даёт **+5.48 п.п.**
(95% CI не включает 0), тот же знак, что старый `gold_unspent_at_death_avg`
(**+7.70 п.п.** на 5.5k Stage 2). Оба — прокси-маркеры невыгодного
неистраченного золота в момент смерти/игры, но положительный условный
коэффициент после контроля `W` остаётся контринтуитивным и трактуется как
условная ассоциация/остаточный конфаундинг, не как причинный эффект.
`my_lane_support_balance_15_pct` — незначим (+0.08, CI пересекает 0).

---

## 6. Data Scaling Study на 20k

Команда:
`python run_scaling_study.py --data data/player_match.parquet --dataset-tag snap_20k --steps 500 1000 2500 5000 10000 14000`
(+ автоматический полный train 14 497). Логированы базовые Stage 1
LogReg/LightGBM (auto-признаки, leaky end-of-game) и Stage 2.5 early-clean
LogReg/LightGBM, плюс CPI-reference. Таблица:
`reports/scaling_snap_20k.csv`, график:
`reports/figures/scaling_curves.png` (2×3: Win ROC-AUC, Adj-Tier AUC,
Rank Spearman, Split-Half r, Teammate corr, Within-tier teammate corr).

| n_train_matches | LogReg AUC / Rankρ / SH r | LGBM AUC / Rankρ / SH r | Stage2.5 LogReg AUC / Rankρ / SH r | Stage2.5 LGBM AUC / Rankρ / SH r |
|---:|---|---|---|---|
| 500 | 0.9849 / 0.0247 / 0.1458 | 0.9753 / 0.0166 / 0.1124 | 0.9289 / -0.0034 / 0.1465 | 0.9332 / -0.0031 / 0.1712 |
| 1 000 | 0.9876 / 0.0404 / 0.1765 | 0.9815 / 0.0203 / 0.1198 | 0.9296 / -0.0090 / 0.1382 | 0.9365 / -0.0039 / 0.1624 |
| 2 500 | 0.9890 / 0.0511 / 0.1739 | 0.9868 / 0.0237 / 0.1186 | 0.9309 / -0.0092 / 0.1269 | 0.9417 / -0.0049 / 0.1605 |
| 5 000 | 0.9895 / 0.0531 / 0.1743 | 0.9883 / 0.0260 / 0.1348 | 0.9309 / -0.0095 / 0.1258 | 0.9435 / -0.0029 / 0.1406 |
| 10 000 | 0.9898 / 0.0509 / 0.1722 | 0.9896 / 0.0221 / 0.1493 | 0.9313 / -0.0092 / 0.1167 | 0.9447 / -0.0039 / 0.1200 |
| 14 000 | 0.9900 / 0.0492 / 0.1713 | 0.9901 / 0.0238 / 0.1361 | 0.9315 / -0.0103 / 0.1142 | 0.9448 / -0.0040 / 0.1127 |
| **14 497 (all)** | **0.9900 / 0.0493 / 0.1729** | **0.9904 / 0.0230 / 0.1364** | **0.9315 / -0.0098 / 0.1150** | **0.9446 / -0.0039 / 0.0991** |
| CPI ref | 0.7698 / 0.1476 / 0.5714 | — | — | — |

Наблюдения:
- Рост train с 500 до 14 497 почти не меняет AUC базовых leaky-моделей
  (0.985→0.990) и не улучшает teammate independence (0.953→0.962/0.973);
  scaling насыщается очень рано — признаки читают конец игры, а не мастерство.
- Stage 2.5 early-clean LGBM выигрывает +1.1 п.п. AUC на дистанции
  500→14 497 (0.9332→0.9446), LogReg почти плоский (0.9289→0.9315);
  `within_tier_teammate_corr` остаётся ~0.82–0.84 (win-сигнал разделяется
  командой), Split-Half r слегка падает с ростом модели (0.171→0.099) —
  переобучение на командных исходах. Вывод: 20k даёт запас для честных
  моделей, но для ранжирования по тиру нужен Skill-подход, а не scaling win-моделей.

---

## 7. Артефакты, воспроизводимость, тесты

```powershell
python -m src.splits --data data\player_match.parquet --refresh-stability-pin
python 02b_stage2_5_20k_and_ebm.py --data data\player_match.parquet
python run_scaling_study.py --data data\player_match.parquet --dataset-tag snap_20k --steps 500 1000 2500 5000 10000 14000
python -m pytest tests -q
```

- Лидерборд: `reports/leaderboard.csv` (новые колонки `within_tier_teammate_corr`;
  все прежние строки сохранены).
- Сводка Stage 2.5: `reports/stage2_5_summary.json` (сплит-инварианты,
  alpha search, residualization, EBM/TreeSHAP, head_diagnostics, DML).
- Причинная таблица: `reports/stage2_5_causal_effects.csv`.
- Scaling: `reports/scaling_snap_20k.csv`, `reports/figures/scaling_curves.png`.
- Лог: `docs/EXPERIMENTS_LOG.md` (обновлён через ExperimentTracker).
- Прогоны Stage 2.5:
  - `20261227_194332_10a564_stage25_clean_logreg`
  - `20261227_194509_bf2a81_stage25_clean_lgbm`
  - `20261227_194547_ae65dc_stage25_early_logreg`
  - `20261227_194707_b81d6a_stage25_early_lgbm`
  - `20261227_195032_0699a7_stage25_residual_deconfounded`
  - `20261227_195217_8cf48d_stage25_dual_head_skill_impact`
  - `20261227_195422_c0faeb_stage25_clean_ebm`
- Графики Stage 2.5: `reports/figures/02b_stage2_5_20k_and_ebm/`.
- Окружение: Python 3.11.9, pandas 3.1.2, numpy 2.4.6, scikit-learn 1.9.1,
  LightGBM 4.7.0, shap 0.51.0, interpret 0.7.8.
- Проверки целостности: `assert_pinned_disjoint` OK (train 14 497 / val 500 /
  test 1 000 / stability 3 408 / excluded_stability 592 матчей; 0 пересечений);
  `test_match_ids` и `val_match_ids` bit-for-bit не изменены;
  `pytest` — все тесты зелёные (см. финальный прогон).
