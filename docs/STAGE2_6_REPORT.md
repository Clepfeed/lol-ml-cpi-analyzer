# Stage 2.6: диагностика `player_rank_spearman = 0.0736`, AFK-фильтр и усиление Skill Head

**Дата:** 28.12.2026
**Репозиторий:** `E:\Code\Portfolio\lol-ml-cpi-analyzer`
**Данные:** `data/player_match.parquet` — 199 970 строк / 19 997 матчей;
`data/timeline_frames.parquet` — 5 975 630 кадров (используются строго минуты `1..15`).
**Экзамен:** тот же замороженный `configs/pinned_eval_ids.json` (test 1 000 / val 500 /
stability 3 408 матчей, 151 игрок, test/val не изменялись).
**Единый прогон:** `python 02c_stage2_6_skill_and_diag.py --data data\player_match.parquet --timeline data\timeline_frames.parquet`
**Сводка:** `reports/stage2_6_summary.json`.
**Полный итоговый отчёт для Stage 3:** [`docs/STAGE2_6_FULL_REPORT.md`](STAGE2_6_FULL_REPORT.md).

---

## 1. Разгадка `player_rank_spearman = 0.0736`

### 1.1. Состав 151 stability-игрока (не проблема тиров/ролей)

По `data/player_match.parquet` и `stability_split` (4 259 строк, 151 игрок с `>= 20` играми):

- **Тиры:** все 10 тиров представлены — IRON 14, BRONZE 7, SILVER 12, GOLD 12,
  PLATINUM 15, EMERALD 12, DIAMOND 13, MASTER 14, GRANDMASTER 19, CHALLENGER 33
  (игроки не сидят в 1–2 тирах). У 39 игроков `tier_numeric` внутри stability-игр
  может немного отличаться (медиана ранга используется как раньше).
- **Роли:** TOP 32, JUNGLE 31, MID 45, BOTTOM 23, SUPPORT 20 — все 5 ролей есть;
  в каждом тире представлено несколько ролей.
- **Смещение ролей** проверено: средние скора по ролям различаются слабо, а
  внутриролевой Spearman высокий; role-adjusted метрика отличается от глобальной
  всего на ~0.002–0.004. Роли не были причиной `0.0736`.

### 1.2. Настоящая причина — баг выравнивания в `compute_player_rank_spearman`

В `src/evaluator.py` было:

```python
if row_index.size and df.index.isin(row_index).all():
    rank_aligned = ranks.reindex(row_index).to_numpy(dtype=float)
elif "row_pos" in rows.columns:
    rank_aligned = ranks.to_numpy(dtype=float)[rows["row_pos"].to_numpy(dtype=int)]
```

`df.index.isin(row_index).all()` проверял, что **весь** индекс полного фрейма
(199 970 меток) входит в подвыборку stability (4 259 меток) — для подвыборки это
всегда `False`. Код падал в ветку `row_pos`. Но `make_pinned_stability_eval`
строит `StabilityEvalSplit` на отфильтрованном фрейме стабильных матчей, поэтому
`row_pos` — это позиция **внутри подвыборки stability (0..34 079)**, а не строка
полного фрейма. В результате ранги брались у совсем других строк датасета:
корреляция истинного среднего скора Dual-Head Skill+Impact с чужими рангами и
дала `0.0736`.

Почему не сломались остальные метрики: `rank_spearman` на test и
`split_half_r` используют прямое выравнивание по строкам/`row_index` и не
затрагивали эту ветку. Баг был только в диагностическом `player_rank_spearman`.

**Исправление:** проверка `pd.Index(row_index).isin(df.index).all()` (все ли
метки stability присутствуют в df) и приоритетное выравнивание по `row_index`;
`row_pos` оставлен только как fallback. Добавлены регрессионный тест на
подвыборку с `row_pos != row_index`, а также `player_rank_spearman_by_role` и
`player_rank_spearman_role_adjusted` (вычитание среднего по доминирующей роли
игрока из скора и ранга).

### 1.3. Пересчёт Stage 2.5 артефактов после исправления

Те же `stability_oof_predictions.parquet` из Stage 2.5, корректное выравнивание:

| Модель Stage 2.5 | Было (баг) | Стало `player_rank_spearman` | Role-adjusted | By role (TOP / JUNGLE / MID / BOTTOM / SUPPORT) |
|---|---:|---:|---:|---|
| `stage25_clean_logreg` | -0.0471 | 0.1476 | 0.1718 | 0.30 / 0.17 / 0.11 / 0.05 / 0.30 |
| `stage25_clean_lgbm` | -0.0184 | 0.1862 | 0.2170 | 0.40 / 0.26 / 0.10 / 0.05 / 0.40 |
| `stage25_early_logreg` | -0.0220 | 0.0958 | 0.1260 | 0.28 / 0.10 / 0.07 / -0.03 / 0.25 |
| `stage25_early_lgbm` | 0.0029 | 0.1346 | 0.1729 | 0.33 / 0.27 / 0.05 / 0.10 / 0.26 |
| `stage25_clean_ebm` | 0.0088 | 0.1111 | 0.1395 | 0.33 / 0.24 / 0.03 / 0.01 / 0.10 |
| `stage25_residual_deconfounded` | 0.0047 | 0.2097 | 0.2354 | 0.26 / 0.30 / 0.14 / 0.12 / 0.48 |
| **`stage25_dual_head_skill_impact`** | **0.0736** | **0.8950** | **0.8911** | 0.89 / 0.84 / 0.84 / 0.95 / 0.90 |

То есть Skill-голова/ранжирование Stage 2.5 на 151 stability-игроке на самом деле
уже давали сильную ранговую корреляцию; проблема была в диагностике, а не в
модели.

---

## 2. Изменения в коде и техдолг

| Файл | Изменения |
|---|---|
| `src/evaluator.py` | Исправлено выравнивание `player_rank_spearman`; добавлены `by_role`, `by_role_n_players`, `role_adjusted` в `player_rank_spearman_details`, а также `player_rank_spearman_by_role` и `player_rank_spearman_role_adjusted` в `details`. Добавлен `details["test_no_afk"]` — метрики на test без матчей, где у кого-либо `had_afk_teammate == True` (по `match_id`). Убран `Pandas4Warning` в `update_leaderboard` (строковые `fillna` через `string` dtype). |
| `src/timeline_features.py` | Новый модуль: строго минуты `1..15` из `timeline_frames.parquet`; `cs_at_5/10/15`, `xp_at_5/10/15`, `cs_diff_at_10/15`, `xp_diff_at_10/15` против оппонента по роли, `gold_hoarding_early_15_pct` (минуты 5..15 с `current_gold >= 1300`), `roam_entropy_15`, `roam_zone_changes_15` и role-scoped SUP/JG версии. Минута 0 и кадры `minute > 15` отбрасываются до агрегации. |
| `src/role_features.py` | Role Z-score по **train** для `cspm`, `vision_per_m`, `wards_cleared_per_m`, `dpm`, `deaths_per_30m`, `lane_minions_first_10m` (`mean/std` по роли только на train-mask). |
| `src/features.py` | Константы `STAGE26_TIMELINE_NUMERIC`, `STAGE26_ROLE_Z_NUMERIC`, `STAGE26_SKILL_HEAD_FEATURES` (49 признаков: 48 numeric + `position`). |
| `02c_stage2_6_skill_and_diag.py` | Один прогон: baseline vs enhanced Skill Head и baseline vs enhanced Dual-Head на тех же pinned ID; AFK-матчи исключаются из train по умолчанию (`--include-afk-train` отключает); `details` содержит `player_rank_spearman_skill_head`, `player_rank_spearman_dual_head`, их by-role/role-adjusted и `test_no_afk`. |
| `tests/` | Регрессия выравнивания `row_index` vs `row_pos`, `by_role`/`test_no_afk`, отсутствие `Pandas4Warning`, timeline-признаки строго `1..15` (пост-15 и минута 0 не влияют), role Z-score только по train; CLI smoke `--refresh-stability-pin` на синтетическом parquet. |
| Документация | Синхронизированы `README.md`, `docs/EXPERIMENT_PLAN.md`, `docs/ANTI_LEAKAGE_RULES.md`; этот отчёт. |

**AFK-фильтр Stage 2.6:** всего 1 187 матчей с `had_afk_teammate == True`; из train
исключено **853 матча** (14 497 → 13 644 матчей, 144 970 → 136 440 строк).
В test — 56 AFK-матчей (чистый срез `test_no_afk`: 9 440 строк), в pinned
stability — 207 матчей. Test/val/stability ID не менялись.

---

## 3. Результаты Stage 2.6 (test 1000 матчей / 10 000 строк; AFK-clean train)

| Модель | Win AUC | Rank ρ | Adj-Tier AUC | Split-Half r | Teammate corr | Within-tier corr | Player rank ρ | Role-adj. ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage26_skill_baseline` (28 фич, Stage 2.5 skill + AFK train) | — | 0.7215 | 0.6049 | 0.9679 | 0.7038 | 0.1308 | 0.9115 | 0.9096 |
| **`stage26_skill_enhanced`** (49 фич: +timeline 1..15 +role Z) | — | **0.7502** | **0.6129** | **0.9722** | 0.7352 | **0.1267** | **0.9233** | **0.9215** |
| `stage26_dual_head_baseline` (Impact + baseline Skill) | 0.7863 | 0.5132 | 0.5602 | 0.8999 | 0.7376 | 0.6062 | 0.8963 | 0.8942 |
| **`stage26_dual_head_enhanced`** (Impact + enhanced Skill) | **0.7870** | **0.5317** | **0.5624** | **0.9108** | 0.7553 | 0.6204 | **0.9103** | **0.9090** |

Наблюдения:

- **Усиление Skill Head сработало по всем ключевым метрикам:** `rank_spearman`
  0.7215 → **0.7502** (+0.029), `adjacent_tier_auc` 0.6049 → 0.6129,
  `split_half_r` 0.9679 → **0.9722**, `player_rank_spearman` 0.9115 → **0.9233**
  (+0.012), `within_tier_teammate_corr` 0.1308 → **0.1267** (остаётся < 0.25).
- **Dual-Head улучшился вместе с Skill Head** при том же Impact Head:
  `rank_spearman` 0.5132 → **0.5317**, `split_half_r` 0.8999 → **0.9108**,
  `player_rank_spearman` 0.8963 → **0.9103**; `within_tier_teammate_corr` 0.6062 →
  0.6204 (общий win-сигнал команды у Impact Head — как и в Stage 2.5).
- **Чистый срез `test_no_afk` (9 440 строк, исключено 56 AFK-матчей):**
  enhanced Skill Head `rank_spearman` 0.7455 (vs 0.7502 на полном test),
  `within_tier` 0.1156; enhanced Dual-Head `win_roc_auc` 0.7879, `rank_spearman`
  0.5267, `within_tier` 0.6199 — выводы не зависят от AFK-матчей.
- **By-role Player rank ρ (enhanced Skill):** TOP 0.925, JUNGLE 0.888, MID 0.843,
  BOTTOM 0.959, SUPPORT 0.943 — после role Z-score SUPPORT вырос с 0.866 до
  0.943; роль больше не путается со скиллом.
- **Вклад новых признаков (LightGBM gain, enhanced Skill):** топ —
  `cs_at_15` (947k), `cspm` (941k), `wards_cleared_per_m_role_z` (790k),
  `wards_placed_per_m` (538k), `roam_entropy_15` (411k), `max_cs_adv_lane_opp`
  (411k), `cs_diff_at_15` (373k), `gold_unspent_at_death_avg` (313k),
  `wards_cleared_per_m` (289k), `cspm_role_z` (182k). То есть работают и ранние
  timeline-агрегаты (строго до 15:00), и role-нормализация.

### Роль-центрированные Z-score статистики (train 136 440 строк)

Для примера `cspm`: SUPPORT mean 1.25 / std 0.63, JUNGLE 6.82 / 1.30,
TOP 6.94 / 1.44, MID 6.96 / 1.47, BOTTOM 7.31 / 1.46 — глобальный mean 5.85 / 2.65.
Именно эти (только train) `mean/std` используются для `<metric>_role_z` на всех
сплитах; полный набор stats — в `reports/stage2_6_summary.json` (`role_z_stats`).

---

## 4. Проверки

- `python -m pytest tests -q` — **166 passed** (включая новые регрессионные
  тесты Stage 2.6 и smoke CLI `--refresh-stability-pin`).
- Pinned split: test 1 000 / val 500 / stability 3 408 / excluded 592 матча;
  `assert_pinned_disjoint` OK; test/val match_id не изменены.
- Timeline-признаки: тест сравнивает фичи с/без постовых кадров > 15 и минуты 0 —
  полное совпадение; функция дополнительно фильтрует `minute` в `1..15` внутри.
- Прогон Stage 2.6 артефакты: `experiments/20261227_2117*_stage26_*`;
  графики: `reports/figures/02c_stage2_6_skill_and_diag/`.
