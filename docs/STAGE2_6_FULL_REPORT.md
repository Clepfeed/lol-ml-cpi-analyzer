# Stage 2.6 — полный итоговый отчёт перед Stage 3

**Дата:** 28.12.2026
**Репозиторий:** `E:\Code\Portfolio\lol-ml-cpi-analyzer`
**Данные:** `data/player_match.parquet` — 199 970 строк / 19 997 матчей;
`data/timeline_frames.parquet` — 5 975 630 кадров (в признаки идут строго минуты `1..15`).
**Замороженный экзамен:** `configs/pinned_eval_ids.json` **не изменялся**:
test 1 000 матчей / 10 000 строк, val 500 матчей, stability 3 408 матчей / 151 игрок.
**Коммиты:** `47a26ce` — базовый Stage 2.6 (исправление `player_rank_spearman`, AFK-фильтр,
timeline `1..15`, role Z-score); `006ad3e` — новые диагностики `stability_diagnostics`,
тесты, пересчёт CPI / Stage 2.5 / Stage 2.6, обновление лидерборда и графиков.
Данные пересчёта: `reports/stage2_6_full_refresh.json`, `reports/stage2_6_summary.json`,
`reports/leaderboard.csv`.

---

## 1. Разгадка `player_rank_spearman = 0.0736` из Stage 2.5

### 1.1. Состав stability-когорты (151 игрок / 4 259 строк, `>= 20` игр)

- **Тиры (по доминирующему `tier_label` игрока):** IRON 14, BRONZE 7, SILVER 12,
  GOLD 12, PLATINUM 15, EMERALD 12, DIAMOND 13, MASTER 14, GRANDMASTER 19,
  CHALLENGER 33. Игроки распределены по **всем 10 тирам**; у 39 игроков
  `tier_numeric` внутри stability-игр не строго константен (используется медиана).
- **Роли (`position`):** TOP 32, JUNGLE 31, MID 45, BOTTOM 23, SUPPORT 20 —
  все 5 ролей представлены в каждом тире несколькими игроками.
- **Смешение ролей не было причиной:** role-adjusted `player_rank_spearman`
  отличается от глобального на ~0.002–0.004; внутриролевые значения высокие
  (см. таблицу ниже). Ни тиры, ни роли не «схлопнуты».

### 1.2. Баг в `src/evaluator.py::compute_player_rank_spearman`

Было:

```python
if row_index.size and df.index.isin(row_index).all():
    rank_aligned = ranks.reindex(row_index).to_numpy(dtype=float)
elif "row_pos" in rows.columns:
    rank_aligned = ranks.to_numpy(dtype=float)[rows["row_pos"].to_numpy(dtype=int)]
```

`df.index.isin(row_index).all()` проверял, что **весь** индекс полного фрейма
(199 970 меток) входит в stability-подвыборку (4 259 меток) — для подвыборки
это всегда `False`. Код падал в `row_pos`, но `make_pinned_stability_eval`
строит split на отфильтрованном стабильном подфрейме, поэтому `row_pos` —
позиция **внутри подвыборки stability (0..34 079)**, а не строка полного фрейма.
Ранги брались у чужих строк → корреляция с шумом `0.0736`.

**Исправление:** проверка `pd.Index(row_index).isin(df.index).all()` и
приоритетное выравнивание по `row_index` (labels полного фрейма); `row_pos`
оставлен только fallback. Добавлены регрессионный тест и
`player_rank_spearman_by_role` / `player_rank_spearman_role_adjusted`
(вычитание среднего по доминирующей роли игрока из скора и ранга).
Метрики `rank_spearman` на test и `split_half_r` баг не затрагивал.

### 1.3. До/после исправления (те же артефакты Stage 2.5)

| Модель Stage 2.5 | Было (баг) | Стало player_rank ρ | Role-adjusted | By role TOP / JUNGLE / MID / BOTTOM / SUPPORT |
|---|---:|---:|---:|---|
| `stage25_clean_logreg` | -0.0471 | 0.1476 | 0.1718 | 0.30 / 0.17 / 0.11 / 0.05 / 0.30 |
| `stage25_clean_lgbm` | -0.0184 | 0.1862 | 0.2170 | 0.40 / 0.26 / 0.10 / 0.05 / 0.40 |
| `stage25_early_logreg` | -0.0220 | 0.0958 | 0.1260 | 0.28 / 0.10 / 0.07 / -0.03 / 0.25 |
| `stage25_early_lgbm` | 0.0029 | 0.1346 | 0.1729 | 0.33 / 0.27 / 0.05 / 0.10 / 0.26 |
| `stage25_clean_ebm` | 0.0088 | 0.1111 | 0.1395 | 0.33 / 0.24 / 0.03 / 0.01 / 0.10 |
| `stage25_residual_deconfounded` | 0.0047 | 0.2097 | 0.2354 | 0.26 / 0.30 / 0.14 / 0.12 / 0.48 |
| **`stage25_dual_head_skill_impact`** | **0.0736** | **0.8950** | **0.8911** | **0.89 / 0.84 / 0.84 / 0.95 / 0.90** |

Stage 2.6 (после исправления и обновления моделей): Skill baseline 0.9115
(role-adjusted 0.9096, по ролям 0.824–0.955), **Skill enhanced 0.9233**
(0.9215, SUPPORT вырос 0.866 → 0.943), Dual baseline 0.8963, **Dual enhanced
0.9103** (0.9090). Benchmark #0 CPI (20k) — 0.5836 (role-adjusted 0.6272).

---

## 2. Что добавлено в Stage 2.6 и как изменились метрики

### 2.1. Изменения

- **AFK-фильтр train:** матчи, где хотя бы у одного игрока
  `had_afk_teammate == True`, исключаются из train по `match_id` (по умолчанию;
  `--include-afk-train` отключает). Всего таких матчей 1 187; из train удалено
  **853 матча** (14 497 → 13 644 матчей, 144 970 → 136 440 строк). В test —
  56 AFK-матчей, в pinned stability — 207. Test/val/stability ID не менялись.
  В `details["test_no_afk"]` считается чистый срез test: 9 440 строк.
- **Timeline-признаки строго минут `1..15`** (`src/timeline_features.py`):
  `cs_at_5/10/15`, `xp_at_5/10/15`, `cs_diff_at_10/15`, `xp_diff_at_10/15`
  против оппонента по роли; `gold_hoarding_early_15_pct` (доля минут 5..15 с
  `current_gold >= 1300`); `roam_entropy_15`, `roam_zone_changes_15` и
  role-scoped SUP/JG версии. Минута 0 и кадры `minute > 15` отбрасываются до
  агрегации (проверено тестом: удаление/изменение постовых кадров не меняет ни
  одного признака).
- **Role Z-score по train** (`src/role_features.py`): `cspm`, `vision_per_m`,
  `wards_cleared_per_m`, `dpm`, `deaths_per_30m`,
  `lane_minions_first_10m` нормализуются mean/std **только по train** внутри
  каждой роли (для примера `cspm`: SUPPORT 1.25±0.63, JUNGLE 6.82±1.30,
  TOP 6.94±1.44, MID 6.96±1.47, BOTTOM 7.31±1.46; глобально 5.85±2.65).
- **Новые диагностики `stability_diagnostics`** в `src/evaluator.py`
  (подробнее в §4): `within_player_win_auc`, `within_player_on_role_win_auc`,
  `within_player_score_std`, `on_role_split_half_r/spearman`,
  `autofill_rate_pct`, `autofill_score_delta`; в `details["stability_diagnostics"]`
  также медианы, `n_players_for_within_auc`, `n_on_role_players`, пороги и
  разбивка по доминирующим ролям. Новые колонки добавлены в `reports/leaderboard.csv`.

### 2.2. Skill Head / Dual-Head: baseline vs enhanced (test 1 000 матчей)

| Модель | Win AUC | Rank ρ | Adj-Tier AUC | Split-Half r | On-role SH r | Within-player win AUC | Within-tier mate corr | Player rank ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage26_skill_baseline` | — | 0.7215 | 0.6049 | 0.9679 | 0.9736 | 0.5060 | 0.1308 | 0.9115 |
| **`stage26_skill_enhanced`** | — | **0.7502** | **0.6129** | **0.9722** | **0.9749** | 0.4920 | **0.1267** | **0.9233** |
| `stage26_dual_head_baseline` | 0.7863 | 0.5132 | 0.5602 | 0.8999 | 0.8573 | 0.8746 | 0.6062 | 0.8963 |
| **`stage26_dual_head_enhanced`** | **0.7870** | **0.5317** | **0.5624** | **0.9108** | **0.8728** | **0.8750** | 0.6204 | **0.9103** |

Enhanced Skill Head: `rank_spearman` +0.029, `adjacent_tier_auc` +0.008,
`split_half_r` 0.9722, `on_role_split_half_r` 0.9749, `within_player_score_std`
1.125 при общем std 2.154 (ratio 0.522 — не «плоская» модель), `player_rank_spearman`
+0.012. `within_player_win_auc` у Skill Head ~0.49–0.51, потому что он обучался
на `tier_numeric` (мастерство), а не на исход матча; это ожидаемо и отражено
в §4.

### 2.3. Чистый срез `test_no_afk` (9 440 строк, исключено 56 AFK-матчей)

| Модель | Win AUC | Win LogLoss | Win Brier | Rank ρ | Adj-Tier AUC | Teammate corr | Within-tier corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skill baseline (no AFK) | — | — | — | 0.7171 | 0.6058 | 0.6991 | 0.1214 |
| Skill enhanced (no AFK) | — | — | — | 0.7455 | 0.6141 | 0.7300 | 0.1156 |
| Dual-Head baseline (no AFK) | 0.7867 | 0.5580 | 0.1887 | 0.5095 | 0.5611 | 0.7359 | 0.6050 |
| Dual-Head enhanced (no AFK) | 0.7879 | 0.5562 | 0.1881 | 0.5267 | 0.5634 | 0.7535 | 0.6199 |

Выводы Stage 2.6 не зависят от AFK-матчей: enhanced Skill остаётся лучше
baseline (0.7455 vs 0.7171), enhanced Dual-Head лучше baseline по win/rank;
AFK-фильтр train не меняет картину test.

---

## 3. Сводная таблица всех ключевых моделей (pinned test 1 000 матчей)

Значения — 3 знака; `—` = метрика не применима (Skill Head не калибровался на
победу). `Player rank ρ` — исправленный `player_rank_spearman` на 151
stability-игроке; все модели пересчитаны новым `evaluator.py`.

| Модель | win_roc_auc | win_logloss | rank_spearman | adjacent_tier_auc | player_rank_spearman | split_half_r | on_role_split_half_r | within_player_win_auc | within_player_on_role_win_auc | within_player_score_std | teammate_corr | within_tier_teammate_corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark #0 CPI (20k) | 0.770 | 0.574 | 0.148 | 0.516 | 0.584 | 0.571 | 0.502 | 0.787 | 0.790 | 15.543 | 0.365 | 0.342 |
| Stage 2.5 clean LogReg | 0.936 | 0.322 | -0.006 | 0.500 | 0.148 | 0.124 | 0.027 | 0.951 | 0.954 | 38.694 | 0.838 | 0.838 |
| Stage 2.5 clean LGBM | 0.955 | 0.275 | 0.000 | 0.501 | 0.186 | 0.105 | -0.002 | 0.961 | 0.960 | 39.311 | 0.886 | 0.886 |
| Stage 2.5 early LogReg | 0.931 | 0.334 | -0.010 | 0.500 | 0.096 | 0.116 | 0.028 | 0.947 | 0.949 | 38.254 | 0.817 | 0.817 |
| Stage 2.5 early LGBM | 0.945 | 0.303 | -0.004 | 0.500 | 0.135 | 0.119 | 0.013 | 0.955 | 0.957 | 38.245 | 0.839 | 0.839 |
| Stage 2.5 residual xG | 0.905 | 0.391 | 0.022 | 0.503 | 0.210 | 0.157 | 0.031 | 0.921 | 0.923 | 33.747 | 0.763 | 0.762 |
| Stage 2.5 EBM | 0.939 | 0.316 | -0.009 | 0.500 | 0.111 | 0.077 | 0.010 | 0.950 | 0.953 | 39.121 | 0.827 | 0.827 |
| Stage 2.5 Dual-Head | 0.787 | 0.558 | 0.511 | 0.560 | 0.895 | 0.898 | 0.857 | 0.874 | 0.873 | 6.735 | 0.735 | 0.604 |
| Stage 2.6 Skill baseline | — | — | 0.721 | 0.605 | 0.912 | 0.968 | 0.974 | 0.506 | 0.498 | 1.124 | 0.704 | 0.131 |
| **Stage 2.6 Skill enhanced** | — | — | **0.750** | **0.613** | **0.923** | **0.972** | **0.975** | 0.492 | 0.487 | 1.125 | 0.735 | **0.127** |
| Stage 2.6 Dual-Head baseline | 0.786 | 0.558 | 0.513 | 0.560 | 0.896 | 0.900 | 0.857 | 0.875 | 0.874 | 6.735 | 0.738 | 0.606 |
| **Stage 2.6 Dual-Head enhanced** | **0.787** | 0.557 | **0.532** | **0.562** | **0.910** | **0.911** | **0.873** | **0.875** | **0.877** | 6.628 | 0.755 | 0.620 |

Ключевой размен: честные win-модели Stage 2.5 (clean/early/EBM/residual)
имеют высокий `win_roc_auc` и `within_player_win_auc` ≈ 0.92–0.96, но почти
нулевую стабильность (`split_half_r` 0.08–0.16, `on_role_split_half_r` ≈ 0);
Skill Head наоборот даёт `split_half_r` 0.97 и `rank_spearman` 0.75, но
`within_player_win_auc` ≈ 0.5. Dual-Head — компромисс: 0.875 / 0.911.

---

## 4. Автофиллы и чувствительность на stability (151 игрок)

### 4.1. Общая статистика когорты

- Доминирующие роли игроков: TOP 32, JUNGLE 31, MID 45, BOTTOM 23, SUPPORT 20.
- **Офф-рольные (autofill) игры:** 1 064 из 4 259 строк = **`autofill_rate_pct = 24.98%`**;
  на мейн-роли 3 195 строк. Игроков, у которых есть и мейн-роль, и автофилл:
  134 из 151.
- **`autofill_score_delta` (off-role minus main-role, среднее по игрокам):**
  отрицательный у всех 12 моделей — офф-роль в среднем снижает балл.
- **`n_on_role_players`:** 120 из 151 игроков имеют `>= 16` игр на мейн-роли;
  на них считается `on_role_split_half_r/spearman` (для 145 игроков хватает
  `>= 10` игр и `>= 3` побед/поражений для on-role `within_player_win_auc`).

### 4.2. Чувствительность и стабильность по моделям

| Модель | split_half_r | on_role_split_half_r | Δ (off−main) | Δ / within std | within_player_auc mean (median) | on-role within AUC | within std | within std / overall std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark #0 CPI | 0.571 | 0.502 | -2.854 | -0.184 | 0.787 (0.787) | 0.790 | 15.543 | 0.927 |
| Stage 2.5 clean LogReg | 0.124 | 0.027 | -7.482 | -0.193 | 0.951 (0.960) | 0.954 | 38.694 | 0.974 |
| Stage 2.5 clean LGBM | 0.105 | -0.002 | -7.183 | -0.183 | 0.961 (0.970) | 0.960 | 39.311 | 0.976 |
| Stage 2.5 early LogReg | 0.116 | 0.028 | -7.189 | -0.188 | 0.947 (0.958) | 0.949 | 38.254 | 0.974 |
| Stage 2.5 early LGBM | 0.119 | 0.013 | -6.912 | -0.181 | 0.955 (0.968) | 0.957 | 38.245 | 0.974 |
| Stage 2.5 residual xG | 0.157 | 0.031 | -5.561 | -0.165 | 0.921 (0.933) | 0.923 | 33.747 | 0.973 |
| Stage 2.5 EBM | 0.077 | 0.010 | -7.492 | -0.192 | 0.950 (0.963) | 0.953 | 39.121 | 0.976 |
| Stage 2.5 Dual-Head | 0.898 | 0.857 | -1.872 | -0.278 | 0.874 (0.889) | 0.873 | 6.735 | 0.769 |
| Stage 2.6 Skill baseline | 0.968 | 0.974 | -0.296 | -0.263 | 0.506 (0.502) | 0.498 | 1.124 | 0.547 |
| **Stage 2.6 Skill enhanced** | **0.972** | **0.975** | -0.272 | -0.242 | 0.492 (0.500) | 0.487 | 1.125 | 0.522 |
| Stage 2.6 Dual-Head baseline | 0.900 | 0.857 | -1.825 | -0.271 | 0.875 (0.887) | 0.874 | 6.735 | 0.767 |
| **Stage 2.6 Dual-Head enhanced** | **0.911** | **0.873** | -1.721 | -0.260 | 0.875 (0.889) | 0.877 | 6.628 | 0.755 |

Наблюдения:

- Автофилл стабильно «стоит» модели **~16–28% её внутриигрового std**
  (`Δ/within std` от -0.165 до -0.278) — это не шум, а систематический сдвиг;
  поэтому `on_role_split_half_r` является более чистым сигналом мастерства.
- У всех моделей `on_role_split_half_r` ниже `split_half_r`: для Skill Head
  всего на 0.003 (0.972→0.975 — даже чуть выше за счёт удаления шумных
  автофиллов), у Dual-Head 0.911→0.873, у CPI 0.571→0.502. У win-моделей
  Stage 2.5 стабильность остаётся ~0.
- `within_player_win_auc` различает «чувствительность к победе внутри игрока»
  и «стабильность уровня»: Stage 2.5 clean/early/EBM имеют 0.92–0.96 (они
  хорошо отделяют победы/поражения внутри серии), но `split_half_r` ~0.1
  (уровень игрока не воспроизводится); Skill Head имеет 0.49–0.51 (не
  предсказывает победу — так задумано target=`tier_numeric`), но 0.97
  стабильности; Dual-Head объединяет оба свойства (0.875 AUC и 0.911
  Split-Half). **Плоская модель** (константа по игроку + шум 0.01) даёт
  высокий `split_half_r`, но `within_player_win_auc ≈ 0.50` и
  `within_player_score_std ≈ 0.01`; это закреплено тестом.
- `within_player_score_std / overall_std` у Skill Head 0.52–0.55 — модель не
  сжимает оценки игрока в точку (реальный разброс ~1.12 при общем 2.06–2.15).

---

## 5. Топ-15 признаков обновлённых голов и критерии Stage 3

### 5.1. Skill Head enhanced — top-15 по LightGBM gain

| # | Признак | Importance |
|---:|---|---:|
| 1 | `cs_at_15` | 947 042 |
| 2 | `cspm` | 941 030 |
| 3 | `wards_cleared_per_m_role_z` | 790 388 |
| 4 | `wards_placed_per_m` | 537 929 |
| 5 | `roam_entropy_15` | 411 445 |
| 6 | `max_cs_adv_lane_opp` | 411 063 |
| 7 | `cs_diff_at_15` | 372 658 |
| 8 | `gold_unspent_at_death_avg` | 313 072 |
| 9 | `wards_cleared_per_m` | 289 090 |
| 10 | `control_wards_per_m` | 220 617 |
| 11 | `cspm_role_z` | 182 364 |
| 12 | `sup_roam_presence_15_pct` | 123 854 |
| 13 | `effective_heal_and_shielding` | 101 148 |
| 14 | `first_death_sec_filled` | 85 429 |
| 15 | `xp_at_15` | 79 688 |

### 5.2. Impact Head — top-15 по LightGBM gain

| # | Признак | Importance |
|---:|---|---:|
| 1 | `deaths_before_obj_per_30m` | 309 131 |
| 2 | `resid_plates_diff` | 285 822 |
| 3 | `dead_time_pct` | 84 684 |
| 4 | `resid_deaths_per_30m` | 46 867 |
| 5 | `resid_gold_diff_at_15` | 33 178 |
| 6 | `assists_at_15` | 23 303 |
| 7 | `resid_dpm` | 20 336 |
| 8 | `resid_kill_participation_pct` | 19 652 |
| 9 | `kills_at_15` | 15 120 |
| 10 | `hoarding_1400g_minutes_pct` | 15 049 |
| 11 | `level_diff_at_15` | 12 987 |
| 12 | `opp_kills_on_teammates_at_15` | 12 518 |
| 13 | `max_cs_adv_lane_opp` | 7 621 |
| 14 | `gold_unspent_at_death_avg` | 6 453 |
| 15 | `resid_dgr` | 6 173 |

Топ Skill Head подтверждает вклад Stage 2.6: `cs_at_15`, `roam_entropy_15`,
`cs_diff_at_15`, `xp_at_15` (timeline `1..15`) и role-нормализованные
`wards_cleared_per_m_role_z`, `cspm_role_z`. Графики:
`reports/figures/02c_stage2_6_skill_and_diag/` (включая обновлённый
`leaderboard_comparison_stage2_6.png` с within-player/on-role метриками) и
`stage26_skill_enhanced_top20_features.png`.

### 5.3. Проверка критериев выхода в Stage 3

| Критерий / ориентир | Статус перед Stage 3 |
|---|---|
| Pinned Eval Set неизменен, изоляция stability от train | ✅ test/val/stability ID не менялись; 0 пересечений |
| Тесты и воспроизводимость | ✅ 169 passed; артефакты и команды зафиксированы |
| Табличный Skill Head: `rank_spearman` / `adjacent_tier_auc` | ✅ 0.7502 / 0.6129; `player_rank_spearman` 0.9233 |
| Честная независимость от тиммейтов (`within_tier_teammate_corr < 0.25` для Skill) | ✅ Skill 0.1267; ⚠️ до цели Stage 3 `|teammate_corr| <= 0.10` не хватает (raw 0.735, within-tier 0.127) |
| `split_half_r >= 0.7` | ✅ Skill 0.9722, on-role 0.9749; ✅ Dual 0.9108; ❌ win-модели Stage 2.5 0.08–0.16 |
| Чувствительность внутри игрока (`within_player_win_auc`, `within_player_score_std`) | ⚠️ Skill ~0.49 (не про победу), Dual 0.875; win-модели 0.95, но нестабильны; новые метрики не дают «плоской» модели пройти незамеченной |
| Stage 3: timeline/нейросеть превосходит табличный baseline по совокупности `win_roc_auc`, `rank_spearman`, `adjacent_tier_auc` | ❌ ещё не запущено; ориентир для преодоления: Dual enhanced 0.7870 / 0.5317 / 0.5624 и Skill rank 0.7502 |
| Stage 3: Student `teacher_fidelity_r2 >= 0.7` | ❌ Student ещё не обучался (`teacher_fidelity_*` пусты) |

**Вывод:** Stage 2.6 блокеры сняты, диагностика `0.0736` закрыта, новые
метрики дают честный контроль «плоских» и нестабильных моделей. К Stage 3
можно переходить с ориентирами: сохранить `on_role_split_half_r >= 0.7`,
поднять `within_player_win_auc` и `rank_spearman` одновременно и снизить
`within_tier_teammate_corr` / `teammate_corr` к цели `<= 0.10`; затем
дистиллировать Student с `teacher_fidelity_r2 >= 0.7`.

---

## 6. Тесты, коммиты, изменённые файлы

- **Тесты:** `python -m pytest tests -q` → **169 passed**, 5 штатных
  `UserWarning` (пропуск stability на синтетике без когорты). Новые тесты:
  `tests/test_stability_diagnostics.py` (плоская модель: высокий split-half,
  `within_player_win_auc ≈ 0.5`, `std ≈ 0`, фильтрация автофилла и on-role
  Split-Half, single-class/короткие игроки не ломают расчёт, missing columns),
  `tests/test_evaluator.py` (совместимость новой группы метрик), ранее —
  регрессия `row_index` vs `row_pos`, `test_no_afk`, CLI `--refresh-stability-pin`.
- **Коммиты:** `47a26ce` — Stage 2.6 baseline; `006ad3e` — новые
  диагностики, тесты, пересчёт Benchmark #0 CPI, ключевых моделей Stage 2.5
  и Stage 2.6, обновление `reports/leaderboard.csv`, графиков и
  `docs/EXPERIMENTS_LOG.md`; текущий коммит — добавление этого отчёта.
  `configs/pinned_eval_ids.json` не изменялся.
- **Изменённые файлы (006ad3e):**
  - код: `src/evaluator.py` (3 новые группы полей + `compute_stability_diagnostics`,
    новые колонки `STABILITY_DIAGNOSTIC_METRICS` / `LEADERBOARD_COLUMNS`),
    `src/tracker.py` (заголовок группы в отчётах),
    `02c_stage2_6_skill_and_diag.py` (сводка и график с новыми метриками);
  - тесты: `tests/test_stability_diagnostics.py`, `tests/test_evaluator.py`;
  - документация: `README.md`, `docs/EXPERIMENT_PLAN.md`,
    `docs/ANTI_LEAKAGE_RULES.md`, `docs/STAGE2_6_REPORT.md`, этот файл;
  - результаты: `reports/leaderboard.csv`, `reports/stage2_6_summary.json`,
    `reports/stage2_6_full_refresh.json`, обновлённые `metrics.json`/`report.md`
    у Stage 2.5 и Stage 2.6 прогонов, новые прогоны
    `experiments/20261228_171150_0bc1bf_benchmark_0_cpi_heuristic`,
    `experiments/20261228_171357_a6b22a_stage26_skill_baseline`,
    `experiments/20261228_171402_73be5e_stage26_skill_enhanced`,
    `experiments/20261228_171407_22a6e9_stage26_dual_head_baseline`,
    `experiments/20261228_171412_2e6706_stage26_dual_head_enhanced`;
    графики `reports/figures/00_cpi_benchmark/*` и
    `reports/figures/02c_stage2_6_skill_and_diag/*`;
  - журнал: `docs/EXPERIMENTS_LOG.md`.
