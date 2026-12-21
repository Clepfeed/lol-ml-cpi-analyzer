# Stage 2 — Clean Features, Residual xG Deconfounding, Dual-Head Skill+Impact и Double ML аудит

**Дата:** 21.12.2026
**Репозиторий:** `E:\Code\Portfolio\lol-ml-cpi-analyzer` (`main`)
**Данные:** `data/player_match.parquet` — 55 300 строк / 5 530 матчей (реальный снапшот, не demo)
**Экзамен:** замороженный `configs/pinned_eval_ids.json` — **не пересоздавался и не изменялся**
(SHA-256 `6BEA3CEF098566553F66C5343E9D03950228A6BCC4633C16E9083886F8084FFB`).
Сплит: train 3 182 матча / 31 820 строк, val 500 / 5 000, test 1 000 / 10 000,
stability 848 матчей / 8 480 строк (34 игрока). Краулер `lol_datataker` не изменялся.

---

## 1. Что реализовано

| Файл | Назначение |
|---|---|
| `src/features.py` | `TEAM_AND_OUTCOME_PROXIES`, `feature_mode="clean_individual"`, детерминированные чистые нормированные/процессные признаки `add_clean_individual_features`, списки `CLEAN_INDIVIDUAL_*` и `SKILL_HEAD_*` |
| `src/deconfound.py` | `OOFResidualizer` (5-fold GroupKFold по `match_id` на train, fold-average `.predict()` на val/test), `oof_group_regression`, ручной Double ML (Robinson residualization) `double_ml_robinson` / `run_causal_audit` |
| `src/stage2.py` | стандартизация голов, комбинация Impact/Skill в шкалу `0..100` (~56), Platt-калибровка вероятности победы на train |
| `02_stage2_clean_and_skill.py` | прогон моделей 2A / 2B / 2C через `ValidationHarness`, alpha-подбор на val, optional EBM, Double ML, графики, лидерборд, summary JSON |
| `tests/test_stage2_clean_features.py` | 7 unit-тестов: отсутствие всех `TEAM_AND_OUTCOME_PROXIES` и `tier*` в X, формулы clean-признаков, OOF-деконфаундинг без утечки `match_id`, Double ML, состав Skill Head |

### Чистый набор `clean_individual` (35 признаков: 34 numeric + `position`)

Категорически исключены из `X` все `TEAM_AND_OUTCOME_PROXIES`: командные суммы/диффы
(`team_*_bounties*`, `teammates_*_bounties*`, `*_bounties*_count`, `team_gold_diff_at_15`,
`team_kills_at_15`, `team_deaths_at_15`, `{top,jungle,mid,bottom,support}_gold_diff_at_15`,
`team_gold_pct`, `team_damage_pct`), финальные слоты и сырые тоталы (`item0..item7`, `kills`,
`deaths`, `assists`, `kda`, `gold_earned`, `cs`, `damage_to_champions`, `damage_to_turrets`,
`damage_taken`, `damage_self_mitigated`, `total_cc_dealt_sec`, `time_ccing_others`,
`vision_score`, `wards_placed`, `wards_cleared`, `control_wards_bought`, `gpm`,
`turret_plates_taken`, `opp_turret_plates_taken`), мета-утечки (`reached_31m`, `queue_id`,
`duration_seconds`, `primary_rune_id`, `primary_rune`, `champion_id`, `patch`, ...).
`tier_label`/`tier_numeric`/`player_rank`/`tier` никогда не подаются в `X`.
`champion` по умолчанию выключен (модели 2A/2B/2C без champion one-hot).

Вместо них детерминированно считаются: `cspm`, `dpm`, `turret_dpm`, `dgr`,
`vision_per_m`, `wards_placed_per_m`, `wards_cleared_per_m`, `control_wards_per_m`,
`cc_per_m`, `mitigated_per_m`, `kill_participation_pct`, `deaths_per_30m`,
`deaths_before_obj_per_30m`, `isolated_deaths_per_30m`, `solo_deaths_per_30m`, `never_died`,
`first_death_sec_filled`, `gold_unspent_at_death_avg` (0 при `deaths == 0`),
`bounties_given`, `bounties_collected`, `team_bounties_presence_pct`, `has_team_bounties`,
`deaths_by_enemy_jungler_at_15`, `gold_diff_at_15`, `cs_diff_at_15`, `level_diff_at_15`,
`kills_at_15`, `deaths_at_15`, `assists_at_15`, `opp_kills_on_me_at_15`,
`opp_kills_on_teammates_at_15`, `level_6_seconds`, `item_1_time_diff_vs_opp_sec`,
`plates_diff = turret_plates_taken - opp_turret_plates_taken`, `position`.

---

## 2. Сравнение Benchmark #0 CPI vs Stage 1 Leaky vs Stage 2 (test = 1000 матчей / 10 000 строк)

| Модель | Win ROC-AUC | Win LogLoss | Win Brier | Rank Spearman ρ | Adj-Tier AUC | Split-Half r | Split-Half ρ | Teammate corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark #0 CPI (`benchmark_0_cpi_heuristic`) | 0.7698 | 0.5741 | 0.1954 | 0.1476 | 0.5157 | 0.7157 | 0.7085 | 0.3650 |
| Stage 1 Leaky LogReg (`baseline_logreg`) | 0.9849 | 0.1573 | 0.0461 | 0.0570 | 0.5074 | 0.2020 | 0.1694 | 0.9626 |
| Stage 1 Leaky LightGBM (`baseline_lightgbm`) | 0.9854 | 0.1555 | 0.0479 | 0.0325 | 0.5040 | 0.0995 | 0.1040 | 0.9704 |
| **2A Clean LogReg** (`stage2_clean_logreg`) | 0.9369 | 0.3230 | 0.0979 | -0.0037 | 0.5002 | -0.0540 | -0.0518 | 0.8558 |
| **2A Clean LightGBM** (`stage2_clean_lgbm`) | 0.9512 | 0.2846 | 0.0884 | -0.0012 | 0.5004 | 0.0631 | 0.0882 | 0.8838 |
| **2B Residual Deconfounded** (`stage2_residual_deconfounded`) | 0.9313 | 0.3349 | 0.1042 | 0.0093 | 0.5020 | 0.1721 | 0.1801 | 0.8555 |
| **2C Dual-Head Skill+Impact** (`stage2_dual_head_skill_impact`) | 0.6751 | 0.6431 | 0.2264 | **0.5968** | **0.5775** | **0.9566** | **0.9502** | 0.6617 |

`teacher_fidelity_*` пусто у всех моделей (Student/teacher не используется).

### Интерпретация

- **2A Clean vs Stage 1:** исключение командных и финальных сырых статов снизило
  `win_roc_auc` с 0.985 до 0.937 (LogReg) / 0.951 (LGBM), а `teammate_corr` — с 0.963/0.970
  до 0.856/0.884. Оставшаяся высокая AUC объясняется тем, что в разрешённый набор по ТЗ входят
  нормированные индивидуальные метрики и ранний лейнинг (`plates_diff`, `deaths_per_30m`, `dpm`,
  `deaths_before_obj_per_30m`, `deaths_at_15`), которые сами по себе сильно связаны с исходом матча.
  Ранжирование по тиру у win-предикторов по-прежнему отсутствует (`rank_spearman ≈ 0`).
- **2B Residual xG:** OOF-деконфаундинг `[position, allies_gd15, allies_kills_15, duration_seconds]`
  объясняет заметную долю дисперсии ключевых статов (OOF R²: `cspm` 0.770, `dpm` 0.336,
  `dgr` 0.279, `kill_participation_pct` 0.249, `plates_diff` 0.185, `deaths_per_30m` 0.174,
  `gold_diff_at_15` 0.091). После замены 7 статов на остатки `Y - Ŷ`:
  `win_roc_auc` 0.951 → 0.931, `teammate_corr` 0.884 → 0.856 (и 0.970 → 0.856 относительно Stage 1),
  `split_half_r` 0.063 → 0.172. Падение teammate_corr умеренное: остатки всё ещё предсказывают
  победу команды через ранние индивидуальные события и дисциплину, а любой сильный win-предиктор
  механически даёт корреляцию score внутри победившей/проигравшей команды.
- **2C Dual-Head:** Skill Head (LightGBM-регрессор на `tier_numeric` только по абсолютным
  execution-метрикам) даёт резкий рост честных метрик ранга и стабильности:
  `rank_spearman` **0.5968** против 0.1476 у CPI и 0.03–0.06 у Stage 1;
  `adjacent_tier_auc` **0.5775** против 0.5157 у CPI;
  `split_half_r` **0.9566** (ρ 0.9502) против 0.7157 (ρ 0.7085) у CPI.
  Цена — падение win-метрик (`win_roc_auc` 0.6751 vs 0.7698 у CPI) и рост `teammate_corr`
  до 0.6617 против 0.3650 у CPI. Важная оговорка: в этом датасете **все 10 игроков каждого матча
  имеют один и тот же `tier_label`** (5 530 из 5 530 матчей), поэтому любой точный предиктор тира
  неизбежно получает коррелированные скоры у тиммейтов; сырой `teammate_corr` здесь частично
  измеряет общий тир матча, а не только «подглядывание» за силой тиммейтов.
- Подбор `alpha` на val (критерий: max val `rank_spearman`, tie-break min |`teammate_corr`|):

| alpha_impact | alpha_skill | val Win AUC | val Rank ρ | val Adj-AUC | val Teammate corr | val score mean (std) |
|---:|---:|---:|---:|---:|---:|---:|
| **0.3** (выбран) | 0.7 | 0.6802 | **0.5900** | 0.5749 | 0.6669 | 56.18 (9.13) |
| 0.5 | 0.5 | 0.8269 | 0.4480 | 0.5522 | 0.7491 | 56.11 (8.50) |
| 0.7 | 0.3 | 0.9094 | 0.2751 | 0.5333 | 0.8245 | 56.04 (9.14) |

  Шкала 2C откалибрована на CPI-подобный диапазон 0..100 со средним ~56
  (test: mean 56.23, std 9.14, min/max 30.47..78.89), вероятность победы — Platt-калибровка
  `LogisticRegression`, обученная только на train combined score.
- **EBM (`interpret`):** библиотека не установлена — шаг корректно пропущен без падения
  (`ebm_status = "skipped: interpret is not installed"`).

---

## 3. Топ-15 признаков голов (LightGBM gain)

### 3.1 Impact Head (Модель 2B, `stage2_residual_deconfounded`)

| # | Признак | Gain |
|---:|---|---:|
| 1 | `resid_plates_diff` | 59 173.70 |
| 2 | `deaths_before_obj_per_30m` | 57 402.30 |
| 3 | `bounties_given` | 44 713.27 |
| 4 | `has_team_bounties` | 17 891.09 |
| 5 | `bounties_collected` | 16 840.59 |
| 6 | `turret_dpm` | 14 375.37 |
| 7 | `resid_gold_diff_at_15` | 11 953.77 |
| 8 | `team_bounties_presence_pct` | 10 132.54 |
| 9 | `missingindicator_team_bounties_presence_pct` | 6 252.64 |
| 10 | `resid_dpm` | 4 549.99 |
| 11 | `gold_unspent_at_death_avg` | 4 189.64 |
| 12 | `resid_kill_participation_pct` | 4 018.73 |
| 13 | `resid_deaths_per_30m` | 3 577.13 |
| 14 | `first_death_sec_filled` | 2 477.09 |
| 15 | `resid_dgr` | 2 438.83 |

### 3.2 Execution Skill Head (`stage2_dual_head_skill_impact`, target `tier_numeric`)

| # | Признак | Gain |
|---:|---|---:|
| 1 | `cspm` | 419 584.92 |
| 2 | `wards_cleared_per_m` | 243 275.23 |
| 3 | `wards_placed_per_m` | 168 463.09 |
| 4 | `gold_unspent_at_death_avg` | 134 344.94 |
| 5 | `control_wards_per_m` | 79 859.31 |
| 6 | `level_6_seconds` | 67 954.63 |
| 7 | `vision_per_m` | 49 155.19 |
| 8 | `deaths_per_30m` | 31 436.02 |
| 9 | `first_death_sec_filled` | 28 345.32 |
| 10 | `dpm` | 19 309.40 |
| 11 | `isolated_deaths_per_30m` | 17 549.23 |
| 12 | `dgr` | 15 165.06 |
| 13 | `team_bounties_presence_pct` | 11 309.84 |
| 14 | `position_JUNGLE` | 6 912.85 |
| 15 | `position_TOP` | 6 424.61 |

---

## 4. Double ML аудит каузальных эффектов (5-fold cross-fitted LightGBM, train 31 820 строк / 3 182 матча)

Метод: ручная Robinson-резервизация (Double ML) без `econml`: на каждом из 5 фолдов по
`match_id` обучаются два LightGBM-регрессора `E[Y|W]` и `E[T|W]`, затем ATE оценивается по
кросс-фит остаткам; SE — робастная influence-function. Конфаундеры
`W = [position, allies_gd15, allies_kills_15, gold_diff_at_15, duration_seconds]`, исход `Y = win`.
Таблица сохранена в `reports/stage2_causal_effects.csv`.

| Фактор `T` | Единица | Подвыборка | N строк / матчей | ATE (п.п. винрейта) | SE (п.п.) | 95% CI |
|---|---|---|---:|---:|---:|---:|
| `deaths_before_obj_per_30m` | +1 смерть до объекта / 30m | all_train | 31 820 / 3 182 | **-11.86** | 0.20 | [-12.25; -11.47] |
| `isolated_deaths_per_30m` | +1 изолированная смерть / 30m | all_train | 31 820 / 3 182 | **-2.11** | 0.13 | [-2.36; -1.85] |
| `gold_unspent_at_death_avg` | +1000g неистраченного золота на смерть | all_train | 31 820 / 3 182 | **+7.70** | 0.72 | [+6.29; +9.11] |
| `team_bounties_presence_pct` | +10 п.п. участия в командных баунти | `has_team_bounties == True` | 26 590 / 3 177 | **-1.05** | 0.08 | [-1.20; -0.90] |

**Осторожная интерпретация:** это условные ассоциации при данном наборе `W` и предпосылке
partial linearity / conditional ignorability; они не доказывают причинность при наличии
ненаблюдаемых конфаундеров. Направления для дисциплины согласуются со здравым смыслом
(смерти до целей и изолированные смерти резко связаны с проигрышем, неистраченное золото —
с более высоким винрейтом). Отрицательный коэффициент `team_bounties_presence_pct` после
контроля за `allies_gd15`/`allies_kills_15`/`gold_diff_at_15` нельзя читать как «участие в баунти
вредит»: это скорее маркер состояния матча/роли (баунти возникают у снежного кома/проигрывающей
стороны) и возможной остаточной конфаундинг-структуры; для причинного вывода нужен отдельный
дизайн/инструменты.

---

## 5. Воспроизводимость, тесты, артефакты

```powershell
python -m pytest tests -q                      # 154 passed, 6 warnings (~12 c)
python 02_stage2_clean_and_skill.py --data data\player_match.parquet
```

- Лидерборд: `reports/leaderboard.csv` — добавлены 4 строки `02_stage2_clean_and_skill`
  (все 17 строк, включая demo/Stage 1, сохранены).
- Лог: `docs/EXPERIMENTS_LOG.md` — 4 новые строки через `ExperimentTracker`.
- Каузальная таблица: `reports/stage2_causal_effects.csv`.
- Сводка запуска: `reports/stage2_summary.json` (run_id, метрики, alpha search, residualization,
  Double ML, ebm_status).
- Прогоны:
  - `20261221_151406_f2a904_stage2_clean_logreg`
  - `20261221_151415_54685f_stage2_clean_lgbm`
  - `20261221_151436_1b92f4_stage2_residual_deconfounded`
  - `20261221_151444_622f0c_stage2_dual_head_skill_impact`
- Графики: `reports/figures/02_stage2_clean_and_skill/` — score distribution, calibration,
  split-half, top-20 features для 2A/2B, top-15 графики Impact Head и Skill Head,
  `leaderboard_comparison_stage2.png`, `stage2_causal_effects.png`.
- Проверки целостности: pinned split disjoint check OK (train 3182 / val 500 / test 1000 /
  stability 848 матчей, 0 пересечений); `configs/pinned_eval_ids.json` не изменён;
  `lol_datataker` не изменялся.
