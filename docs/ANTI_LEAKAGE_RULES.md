# Anti-Leakage Rules — памятка ML-лаборатории

> Главный принцип: **оценка игрока не должна знать исход матча, ранг игрока,
> будущие матчи или выходы учителя**. Любая утечка обесценивает лидерборд:
> модель начинает предсказывать `win`/`rank`, а не индивидуальное мастерство.

Правила зашиты в код: `src/features.py` (`LEAKY_COLUMNS`, `is_leaky_column`,
`select_feature_columns`, `assert_no_leaky_columns`), `src/splits.py`
(`make_group_splits`, `assert_group_disjoint`, `make_stability_eval`,
`make_pinned_splits`) и `src/timeline_features.py` (жёсткий фильтр минут
`1..15` для ранних timeline-признаков).
Тесты: `tests/test_features.py`, `tests/test_splits.py`,
`tests/test_stage26_features.py`, `tests/test_evaluator.py`.

**Статус этапов:** Stage 1 (5.5k baseline), Stage 2 (5.5k clean+skill),
Stage 2.5 (20k EBM/TreeSHAP/DML/scaling) и Stage 2.6 (ранние timeline-признаки
`1..15`, role Z-score, AFK-фильтр train и диагностика) выполнены; реальные
результаты Stage 2.5/2.6 — в `README.md`, `docs/STAGE2_5_20K_REPORT.md`,
`docs/STAGE2_6_REPORT.md` и `reports/stage2_*/summary.json`.

---

## 1. Group Split строго по `match_id`

- Один матч = 10 игроков. **Все 10 строк матча всегда попадают в один и тот же
  сплит** (train / val / test). Игроки одного матча не должны «течь» между
  train и test: иначе модель запоминает матч, тиммейтов и исход.
- `test` (20% матчей) выделяется через `GroupShuffleSplit` по группам `match_id`.
- `train / val` делятся через `StratifiedGroupKFold` (группы — `match_id`,
  стратификация по `win`, при отсутствии `win` — по квартилям ранга).
- После генерации обязательно вызывается `assert_group_disjoint(split, df)` —
  он падает с `AssertionError`, если пересекаются `match_id` или строки.
- K-fold (`make_group_kfold`) также строится только по группам `match_id`.

```python
from src.splits import make_group_splits, assert_group_disjoint

split = make_group_splits(df, test_size=0.2, val_size=0.25, seed=42)
assert_group_disjoint(split, df, group_col="match_id")
```

**Нельзя:** случайный `train_test_split` по строкам, `KFold` без `groups`,
разбиение по игрокам (один игрок в train и test — тоже утечка истории),
подбор гиперпараметров/калибровки на test.

---

## 2. Запрещённые (leaky) колонки

`select_feature_columns` исключает их автоматически, а при явном списке
`features.include` выбрасывает `LeakageError`. Полный список — в
`src/features.py::LEAKY_COLUMNS` / `LEAKY_PREFIXES` / `LEAKY_SUFFIXES` /
`LEAKY_REGEXES`.

| Категория | Примеры колонок | Почему запрещено |
|---|---|---|
| **Target / исход матча** | `win`, `is_win`, `game_result`, `result`, `victory`, `winner`, `team_win` | Это целевая переменная или её прямая копия. |
| **Награда за исход** | `lp`, `lp_gain`, `lp_change`, `lp_delta`, `rank_change`, `promotion`, `win_streak` | Вычисляются из победы/поражения и рейтинга после матча. |
| **Выходы учителя / бенчмарка** | `cpi`, `cpi_*` (`cpi_laning`, `cpi_combat`, …), `weak_link_pen`, `team_context_adj`, `teacher_score`, `student_score`, `win_prob`, `score` | Модель не должна копировать оценку CPI или предсказание учителя, если это не Student-эксперимент с честным `teacher_fidelity`. |
| **Идентификаторы и время** | `match_id`, `game_id`, `player_id`, `puuid`, `summoner_id`, `team_id`, `game_start_timestamp`, `game_version`, `patch` | Идентификаторы позволяют запомнить матч/игрока; время — восстановить сплит. |
| **Метаданные сплита/когорты** | `split`, `fold`, `cohort`, `stability_cohort`, `parity`, `row_index` | Служебные поля оценки, а не признаки игры. |
| **Ранг / тир** | `player_rank`, `rank`, `tier`, `tier_numeric`, `tier_label`, `rank_tier`, `player_tier`, `summoner_tier`, `seed_tier`, `league_points` | Ранг — объект *оценки* (Rank Discrimination), а не вход. Иначе модель выучит ранг вместо игры, а `rank_spearman` станет фейковым. |
| **Агрегаты по всем матчам** | `games_played`, `matches_played`, `win_rate`, `wins`, `losses`, `career_*`, `player_career_games`, `player_avg_*`, `all_time_*` | Утечка из других матчей (включая test) и агрегаты, посчитанные по будущему. |
| **Late-game снапшоты `*_at_31`** | `gold_diff_at_31`, `dragons_team_at_31`, `towers_team_at_31`, `inhibs_team_at_31`, … | Доступны только если игра дошла до 31+ минуты и сильно кодируют состояние/исход матча. Для win-модели запрещены по умолчанию. |
| **Сырые итоговые прокси исхода** | `gold_earned`, `nexus*`, финальные `towers_*`/`inhibs_*` | Итоговые ресурсы/строения конца игры без нормировки на длительность и контекст; используйте `gpm`, `cspm`, `*_at_15`, `first_tower_*`, `turret_plates_taken`. |
| **Прочие идентификаторы экстрактора** | `participant_id`, `champion_id`, `seed_puuid`, `seed_tier` | Служебные ID/метаданные сбора; `champion` и `position` уже дают модель-читаемые категории. |
| **Префиксы/суффиксы-маркеры** | `target_*`, `label_*`, `leak_*`, `post_*`, `future_*`, `post_match_*`, `*_post_match`, `*_after_match` | Явная разметка утечки/будущего. |

> Если ты считаешь, что новую колонку можно использовать (например, честный
> causal-признак по **прошлым** матчам, посчитанный строго до `game_start_timestamp`),
> сначала осознанно обнови `LEAKY_*` и тесты, опиши правило в этом файле и
> проверь, что признак не меняет метрики скачком.

### Что можно давать модели

- Статистику **этого же** матча по конкретному игроку: `kills`, `deaths`,
  `assists`, `kda`, `cspm`, `gpm`, `damage_to_champions`, `vision_score`,
  `gold_diff_at_15`, `cs_diff_at_15`, `deaths_at_15`, `first_blood_victim`,
  `reached_31m`, `bounties_*`, `wards_*`, `turret_plates_taken` и т.п.
- Роль и чемпиона как категориальные признаки (`position`, `champion`) —
  если они не запрещены конфигом.
- Длительность матча и очередь (`duration_seconds`, `queue_id`) — не leaky,
  но помни, что они известны только постфактум; для win-модели это допустимо.
- Командные доли (`team_damage_pct`, `team_gold_pct`) — допустимы, но они
  усиливают `teammate_corr`; следи за метрикой независимости от тиммейтов.
- **Ранние timeline-признаки строго из минут `1..15`** (`timeline_frames.parquet`):
  `cs_at_5`, `cs_at_10`, `xp_at_10`, `xp_diff_at_15` (против оппонента по роли),
  `gold_hoarding_early_15_pct` (доля минут 5..15 с `current_gold >= 1300`),
  `roam_entropy_15` / `roam_zone_changes_15`. Минута 0 и все кадры `minute > 15`
  отбрасываются до агрегации (`src/timeline_features.py`); пост-15 кадры —
  запрещённый источник для раннего Skill Head.
- **Role Z-score** ключевых execution-метрик (`cspm`, `vision_per_m`,
  `wards_cleared_per_m`, `dpm`, `deaths_per_30m`, `lane_minions_first_10m`)
  считается по средним/std **только train** (`src/role_features.py`,
  `train_mask`); val/test/stability не участвуют в оценке mean/std.
- **`had_afk_teammate`** не является признаком модели. Это только служебный
  флаг: в Stage 2.6 матчи, где хотя бы у одного игрока он `True`, исключаются
  из `train` (по `match_id`), а в `details["test_no_afk"]` отдельно считается
  чистый срез test без таких матчей. Test/val/stability pinned ID не меняются.

Проверка перед добавлением фичи:

```python
from src.features import select_feature_columns, find_leaky_columns

cols = select_feature_columns(df, categorical_features=["position", "champion"])
assert not find_leaky_columns(cols)
```

---

## 3. Правила корректной оценки (Validation Harness)

1. **Win-метрики только на test** (`win_roc_auc`, `win_logloss`, `win_brier`).
   Для эвристического CPI вероятность победы получается Platt-калибровкой,
   обученной **только на train** (`run_baseline.py`).
2. **Rank Discrimination** (`rank_spearman`, `adjacent_tier_auc`) считается на
   test: средний скор игрока vs его ранг (Iron=1 … Challenger=10), плюс
   попарное различение соседних тиров.
3. **Split-Half Stability** — только на когорте `stability` (в замороженном
   20k-экзамене — игроки с `>= 20` матчами в когорте: 151 игрок / 3 408 матчей;
   вся когорта `stability` изолирована от train). Матчи каждого игрока
   сортируются хронологически и делятся на чётные/нечётные; корреляция средних
   скора между половинами. **Для ML-моделей скоры для stability считаются
   строго out-of-sample: либо match-grouped K-fold out-of-fold предсказания
   (`src/stability.py::compute_oof_predictions`, preprocessor и модель обучаются
   заново на каждом фолде только на train-матчах фолда), либо финальная модель,
   обученная только на train, применённая к отложенным stability-матчам.
   Нельзя брать in-sample train-скоры или только 20% test-подвыборку.**
   Для детерминированного CPI (без обучения) допустима вся когорта.
4. **Teammate Independence** — корреляция твоего скора со средним скором 4
   тиммейтов (исключая себя). Чем ближе к `0`, тем меньше модель зависит от
   команды. Высокий `|teammate_corr|` — красный флаг: модель ранжирует команду,
   а не игрока. В Stage 2.5 добавлена **`within_tier_teammate_corr`**: из скора
   вычитается среднее по `tier_label` (общий тир матча), затем считается та же
   leave-self-out корреляция. Реальные результаты Stage 2.5 (test 1000 матчей):
   Dual-Head `rank_spearman = 0.5114`, `adjacent_tier_auc = 0.5601`,
   `split_half_r = 0.8984`, `teammate_corr = 0.7351`,
   `within_tier_teammate_corr = 0.6036` (общий исход матча у тиммейтов);
   **Skill Head** после tier-demeaning — **0.1276 (< 0.25)**, а его
   `within_tier_teammate_corr` до вычитания тира была 0.7026. У win-моделей
   `within_tier` остаётся высокой, потому что победа/поражение общие на команду.
5. **Player rank on stability** (`details["player_rank_spearman"]`) — Spearman
   среднего скора игрока за stability-игры против `tier_numeric` на тех же
   151 игроках; дополнительно пишутся `player_rank_spearman_by_role` (по
   доминирующей роли игрока) и `player_rank_spearman_role_adjusted` (после
   вычитания среднего по роли). В Stage 2.5 из-за бага выравнивания
   (`df.index.isin(row_index).all()` падал в `row_pos` подвыборки) печаталось
   `0.0736`; после исправления в Stage 2.6 корректное значение для того же
   артефакта Stage 2.5 — **0.8950** (role-adjusted 0.8911). Для ML-моделей
   выравнивание идёт по `row_index` (метки строк исходного фрейма), а не по
   `row_pos` отфильтрованной когорты.
6. **Teacher Fidelity** (`teacher_fidelity_r2`, `teacher_fidelity_spearman`) —
   только для Student-моделей при дистилляции; для остальных моделей колонки
   пустые.
7. **Clean test slice `test_no_afk`** — в `details` каждой оценки есть метрики
   на test-строках, из которых удалены все матчи с `had_afk_teammate == True`
   хотя бы у одного из 10 игроков (по `match_id`). Основные метрики лидерборда
   остаются на полном замороженном test.
8. **Within-player / on-role diagnostics** (`details["stability_diagnostics"]`
   и новые колонки лидерборда) — считаются только на когорте `stability`,
   без новых данных и без утечки test в обучение:
   `within_player_win_auc` (средний личный ROC-AUC побед vs поражений игрока
   при `>=10` играх и `>=3` победах/поражениях; single-class игроки
   пропускаются), `within_player_on_role_win_auc` (то же на доминирующей роли),
   `within_player_score_std` (средний/медианный разброс скора внутри игрока
   против общего std), `on_role_split_half_r` / `on_role_split_half_spearman`
   (хронологический Split-Half только по играм мейн-роли; для игроков с
   `>=16` играми на мейн-роли; чётность пересчитывается внутри мейн-роли),
   `autofill_rate_pct` (доля офф-рольных игр) и `autofill_score_delta`
   (средняя разница балла автофилл − мейн-роль по игрокам). Это метрики
   честности/чувствительности, а не признаки модели.

### Красные флаги

- `win_roc_auc > 0.98` и одновременно `teammate_corr > 0.3` — модель, скорее
  всего, использует исход/тиммейтов или `*_at_31`/агрегаты.
- `rank_spearman` резко вырос после добавления фичи с рангом/историей — утечка.
- `split_half_r` близко к 1 у стохастической модели на маленькой выборке —
  проверь, не считается ли стабильность на train-предсказаниях.
- В списке признаков появились `win`, `lp_*`, `cpi_*`, `*_at_31`, `player_avg_*`,
  `match_id`, `player_id`, `player_rank`, `tier`, `cohort`.

---

## 4. Чек-лист нового эксперимента

- [ ] Сплит получен через `make_group_splits` / `make_group_kfold` / `make_pinned_splits` (seed в конфиге).
- [ ] `assert_group_disjoint(split, df)` / `assert_pinned_disjoint(split, df)` проходит.
- [ ] Признаки выбираются через `select_feature_columns` (или проверены `assert_no_leaky_columns`).
- [ ] Калибровка/скейлинг/энкодеры/role Z-score обучаются только на train внутри `Pipeline` / по `train_mask`.
- [ ] Timeline-признаки используют только минуты `1..15` (нет кадров `minute > 15` и минуты 0).
- [ ] AFK-матчи исключены из train по `match_id` (если применимо); `had_afk_teammate` не входит в X.
- [ ] Test не использовался для выбора гиперпараметров или калибровки.
- [ ] Оценка идёт через `ValidationHarness` / `evaluate_predictions`; проверены `details["test_no_afk"]` и `player_rank_spearman_by_role`.
- [ ] Запуск сохранён трекером (`experiments/...`, строка в `docs/EXPERIMENTS_LOG.md`).
- [ ] Метрики добавлены в `reports/leaderboard.csv` и проверены пять групп метрик.
