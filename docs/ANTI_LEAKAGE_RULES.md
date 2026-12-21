# Anti-Leakage Rules — памятка ML-лаборатории

> Главный принцип: **оценка игрока не должна знать исход матча, ранг игрока,
> будущие матчи или выходы учителя**. Любая утечка обесценивает лидерборд:
> модель начинает предсказывать `win`/`rank`, а не индивидуальное мастерство.

Правила зашиты в код: `src/features.py` (`LEAKY_COLUMNS`, `is_leaky_column`,
`select_feature_columns`, `assert_no_leaky_columns`) и `src/splits.py`
(`make_group_splits`, `assert_group_disjoint`, `make_stability_eval`).
Тесты: `tests/test_features.py`, `tests/test_splits.py`.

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
3. **Split-Half Stability** — только на когорте `stability` (игроки с
   `>= 25` матчами). Матчи каждого игрока сортируются хронологически и делятся
   на чётные/нечётные; корреляция средних скора между половинами. **Для ML-моделей
   скоры для stability считаются строго out-of-sample: match-grouped K-fold
   out-of-fold предсказания по всей когорте (`src/stability.py::compute_oof_predictions`,
   preprocessor и модель обучаются заново на каждом фолде только на train-матчах
   фолда). Нельзя брать in-sample train-скоры или только 20% test-подвыборку.**
   Для детерминированного CPI (без обучения) допустима вся когорта.
4. **Teammate Independence** — корреляция твоего скора со средним скором 4
   тиммейтов (исключая себя). Чем ближе к `0`, тем меньше модель зависит от
   команды. Высокий `|teammate_corr|` — красный флаг: модель ранжирует команду,
   а не игрока.
5. **Teacher Fidelity** (`teacher_fidelity_r2`, `teacher_fidelity_spearman`) —
   только для Student-моделей при дистилляции; для остальных моделей колонки
   пустые.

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

- [ ] Сплит получен через `make_group_splits` / `make_group_kfold` (seed в конфиге).
- [ ] `assert_group_disjoint(split, df)` проходит.
- [ ] Признаки выбираются через `select_feature_columns` (или проверены `assert_no_leaky_columns`).
- [ ] Калибровка/скейлинг/энкодеры обучаются только на train внутри `Pipeline`.
- [ ] Test не использовался для выбора гиперпараметров или калибровки.
- [ ] Оценка идёт через `ValidationHarness` / `evaluate_predictions`.
- [ ] Запуск сохранён трекером (`experiments/...`, строка в `docs/EXPERIMENTS_LOG.md`).
- [ ] Метрики добавлены в `reports/leaderboard.csv` и проверены пять групп метрик.
