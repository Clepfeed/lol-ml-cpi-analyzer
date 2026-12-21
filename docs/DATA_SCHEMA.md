# Схема данных `player_match.parquet`

Одна строка = один игрок в одном матче. В матче 10 строк: 2 команды × 5 ролей
(`TOP`, `JUNGLE`, `MID`, `BOTTOM`, `SUPPORT`), у победившей команды `win=1`.

## Где лежит файл

`src/data.py` ищет датасет в порядке:

1. `--data path/to/player_match.parquet` или переменная окружения `LOL_PLAYER_MATCH_PARQUET`
2. `data/player_match.parquet` в корне репозитория `lol-ml-cpi-analyzer`
3. `../data/player_match.parquet`, `../../data/player_match.parquet` (локальная раскладка рядом с воркспейсом)
4. Colab: `/content/drive/MyDrive/lol-ml-cpi-analyzer/data/player_match.parquet` и соседние пути
5. Если реального файла нет — синтетический `data/demo_player_match.parquet`
   (генерируется автоматически, в логах и отчётах помечается `SYNTHETIC DEMO`)

Реальные данные производит приватная data factory `lol-datataker` (4 Parquet-файла:
`player_match`, `match_10p`, `timeline_frames`, `timeline_events`); в публичный
репозиторий они не коммитятся. Эвристика CPI живёт в отдельном публичном
репозитории [`lol-match-analytics`](https://github.com/Clepfeed/lol-match-analytics)
(`dashboard/cpi.py`), а в этом репозитории лежит её воспроизводимая копия
`src/cpi_heuristic.py` для Benchmark #0.

> **Важно:** `demo_player_match.parquet` — только запуск «из коробки» и проверка
> инфраструктуры. Его метрики ничего не говорят о реальных игроках. Положите
> настоящий `player_match.parquet` в `data/` и перезапустите `run_baseline.py`.

## Канонические колонки

### Идентификаторы и метаданные

| Колонка | Тип | Назначение |
|---|---|---|
| `match_id` | str | ID матча; группа для strict split |
| `player_id` | str | ID игрока (для player-level метрик и Split-Half) |
| `team_id` | int/str | Сторона/команда (100/200 или 1/2), нужна для `teammate_corr` |
| `champion`, `position` | str | Категориальные признаки (роль нормализуется в верхний регистр) |
| `queue_id`, `game_version`, `duration_seconds` | number/str | Контекст матча |
| `game_start_timestamp` | int (unix seconds/ms) | Хронологическая сортировка игр для чётных/нечётных половин |

### Целевые и оценочные поля (НЕ признаки)

| Колонка | Тип | Назначение |
|---|---|---|
| `win` | 0/1 | Цель для win-метрик (ROC-AUC, LogLoss, Brier) |
| `player_rank` | int 1..10 | Ранг игрока: Iron=1 … Challenger=10 (Rank Discrimination) |
| `tier` | str | Название тира (`Iron` … `Challenger`), альтернатива `player_rank` |
| `cohort` | str | `"stability"` для стабильной когорты, иначе `"general"` |

### Признаки производительности (используются CPI и ML-моделями)

`kills`, `deaths`, `assists`, `kda`, `kill_participation_pct`, `cspm`, `gpm`,
`team_damage_pct`, `team_gold_pct`, `damage_to_champions`, `damage_to_turrets`,
`damage_taken_pct`, `damage_self_mitigated`, `time_ccing_others`,
`gold_diff_at_15`, `cs_diff_at_15`, `level_diff_at_15`,
`support_gold_diff_at_15`, `jungle_gold_diff_at_15`, `bottom_gold_diff_at_15`,
`top_gold_diff_at_15`, `mid_gold_diff_at_15`, `team_gold_diff_at_15`,
`deaths_at_15`, `deaths_by_enemy_jungler_at_15`, `turret_plates_taken`,
`opp_turret_plates_taken`, `first_death_seconds`, `first_blood_victim`,
`first_blood_kill`, `first_blood_assist`, `gold_unspent_at_death_avg`,
`deaths_before_objective_60s`, `solo_deaths`, `isolated_deaths`,
`bounties_given`, `bounties_collected`, `team_kill_bounties_total`,
`team_bounties_presence_pct`, `team_objective_bounties_total`, `vision_score`,
`wards_cleared`, `control_wards_bought`, `first_tower_kill`,
`first_tower_assist`, `reached_31m`.

Late-game снапшоты `*_at_31` (`gold_diff_at_31`, `dragons_team_at_31`,
`barons_team_at_31`, `towers_team_at_31`, `voidgrubs_team_at_31`,
`inhibs_team_at_31` и их `*_enemy_*` пары) присутствуют в демо-данных, но
**запрещены как признаки** (`LEAKY_SUFFIXES = ("_at_31", ...)`).

### Leaky-колонки-приманки в демо-данных

Демо-датасет намеренно содержит `lp_gain`, `player_career_games`,
`player_avg_kda` — `select_feature_columns` обязан их отфильтровать
(проверяется тестами). В реальных данных такие колонки тоже будут отброшены.

## Адаптация реальных колонок (`adapt_schema`)

Экстрактор `lol_datataker/schema.py` пишет `player_match.parquet` с колонками
`puuid`, `role`, `champion_name`, `champion_id`, `tier_numeric`, `tier_label`,
`cohort` (`stratified`/`stability`), `duration_seconds`, `queue_id`,
`reached_31m`, `game_start_timestamp` и т.д. `load_player_match` (и
`ensure_canonical` для готового DataFrame) вызывает `adapt_schema`, который
приводит их к канонической схеме:

| Каноническое имя | Принимаемые алиасы |
|---|---|
| `player_id` | `puuid`, `summoner_id`, `account_id`, `playername` |
| `team_id` | `team`, `team_side`, `side`, `teamid` |
| `position` | `role`, `team_position`, `individual_position`, `lane` (роль в верхнем регистре; `ADC`→`BOTTOM`, `UTILITY`→`SUPPORT`) |
| `champion` | `champion_name`, `championName` (числовой `champion_id` в признаки не попадает) |
| `duration_seconds` | `duration_sec`, `duration`, `game_duration_sec`, `gameDuration` |
| `queue_id` | `queueId`, `queue`, `game_queue_id` |
| `reached_31m` | если нет колонки — выводится из `duration_seconds >= 1860` |
| `win` | `is_win`, `victory`, `game_won`, `won`, `game_result`, `result` (`Win/Loss`, `True/False`, `1/0`) |
| `cohort` | `stability_cohort`, `is_stability_cohort`, `player_cohort`, `is_stability` (bool/0-1/строки); `stratified` нормализуется в `general` |
| `player_rank` | `rank_tier`, `tier_numeric`, `tier_label`, `tier`, `player_tier`, `summoner_tier`, `rank` (названия тиров или 1..10) |

Если в реальных данных нет `player_rank`/`tier`, `cohort`, `team_id` или
`game_start_timestamp`, пайплайн не падает: соответствующие группы метрик
(`rank_*`, `split_half_*`, `teammate_corr`) будут пустыми (`NaN`/`—`), а в
`metrics.json`/отчёте будет указана причина. Для полного лидерборда подготовьте
эти колонки.

### Запрещённые как признаки колонки реального экстрактора

Помимо `*_at_31`, `win`, идентификаторов и агрегатов, `features.py` исключает
`tier_numeric`, `tier_label`, `seed_tier`, `seed_puuid`, `participant_id`,
`champion_id`, `gold_earned` (сырое итоговое золото без поправки на длительность;
используйте `gpm` и контекстные метрики), а также финальные счётчики
`nexus_*`, `towers_*`, `inhibs_*` (кроме разрешённых `first_tower_*` и
`turret_plates_taken`).

Минимально необходимые колонки для baseline: `match_id`, `player_id`, `win`,
`team_id`, `position` + числовые признаки. Для всех 5 групп метрик также нужны
`player_rank` (или `tier`), `cohort` со значением `stability`, `team_id`,
`game_start_timestamp`.

## Синтетические demo-данные

Генератор — `src/data.py::generate_demo_dataset`:

- 1100 матчей × 10 игроков = 11 000 строк, 990 игроков;
- 140 игроков когорты `stability` с 26–35 матчами каждый;
- 10 тиров Iron..Challenger, у каждого игрока фиксированный ранг;
- 5 победителей и 5 проигравших в каждом матче;
- 50 чемпионов, все 5 ролей, `queue_id=420`, длительности 15–65 минут;
- скрытый `latent skill` связан с рангом, статистика зависит от навыка и
  команды-победителя; есть decoy leaky-колонки.

Пересоздать: `python run_baseline.py --regenerate-demo` или
`python -c "from src.data import ensure_demo_dataset; ensure_demo_dataset(regenerate=True)"`.
