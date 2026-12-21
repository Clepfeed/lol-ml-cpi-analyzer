# Stage 1 — первый реальный бенчмарк на снапшоте LoL Analytics

**Дата и время работ:** 21.12.2026, 16:20–16:50 (Europe/Moscow, UTC+3);
в UTC: 13:20–13:50.
**Репозиторий лаборатории:** `E:\Code\Portfolio\lol-ml-cpi-analyzer` (`main`, базовый коммит `d86087c`).
**Источник данных:** `E:\Code\Python\LoL\lol_datataker\data\raw\euw1\raw_cache.sqlite`
(только read-only, снапшот снят `snapshot_extract.py` через `sqlite3.backup()`).
**Краулер:** жив (PID 19180, совпадает с `logs\night.pid`), не останавливался и не изменялся.

---

## 1. Состояние БД и окружения

### На старте работ (21.12.2026 16:20:11 MSK / 13:20:11 UTC)

| Показатель | Значение |
|---|---|
| Краулер | жив, PID 19180 (`night.pid`), 2 процесса python, лог `night_20261221_150730.out.log` активно рос |
| `raw_cache.sqlite` | 502 444 032 байт, mtime 21.12.2026 16:19:50; `-wal` 4 342 512 байт; `-shm` 32 768 байт |
| `matches` | **5 530** (MIN `fetched_at` 2026-12-20T21:27:45+00:00, MAX 2026-12-21T13:20:01+00:00) |
| `timelines` | **5 530** (те же границы) |
| Когорты матчей | `stratified` 4 424, `stability` 1 106 |
| Тираны (`seed_tier`) | IRON 562, BRONZE 497, SILVER 551, GOLD 552, PLATINUM 575, EMERALD 560, DIAMOND 549, MASTER 565, GRANDMASTER 552, CHALLENGER 567 |
| Патчи | 16.24 — 3 961; 16.23 — 1 569 |
| `crawl_progress` (kind='player', status='done') | `stratified` 2 511 игроков, `stability` 139 игроков |
| Свободно на `E:` | 86 857 428 992 байт (~80,9 ГиБ) |
| `lol_datataker\data\processed\euw1\` | пусто (только `.gitkeep`) |
| `configs\pinned_eval_ids.json` | отсутствовал |
| `lol_datataker` git | чисто, коммит `273b1ce` |
| `lol-ml-cpi-analyzer` git | чисто, `main` = `d86087c` (поверх `900a6ea` — коммит смены лицензии на AGPL-3.0) |

На момент передачи в промпте было 4 198 матчей; к началу работ краулер докачал базу до
**5 530 матчей (27,7% от 20 000)**. Остатков прошлых попыток не найдено.

### На момент снапшота (`snapshot_timestamp` = 2026-12-21T13:20:24Z / 16:20:24 MSK)

Снапшот снят **с 5 530 матчей** (read-only backup сделан в начале извлечения, 16:20:23).
Краулер продолжал писать во время и после снапшота: повторный read-only `SELECT` в 16:24:29
показал уже **5 597 матчей** (MAX `fetched_at` 13:24:01 UTC), размер `raw_cache.sqlite`
вырос до 508 190 720 байт. После завершения всех работ краулер продолжает работать.

---

## 2. Выполненные команды

```powershell
# ШАГ 0 — read-only проверки (sqlite3.connect("file:...?mode=ro", uri=True))
# SELECT COUNT(*), MIN/MAX(fetched_at) FROM matches / timelines; GROUP BY cohort/seed_tier/patch; crawl_progress
Get-Process python; Get-Content lol_datataker\logs\night.pid; Get-PSDrive E

# ШАГ 1 — снапшот и валидация (16:20:23–16:24:11, ~219 с)
cd E:\Code\Python\LoL\lol_datataker
python snapshot_extract.py --db data\raw\euw1\raw_cache.sqlite --output-dir data\processed\euw1
python validate_dataset.py --processed-dir data\processed\euw1 --json data\processed\euw1\validation_report.json

# ШАГ 2 — перенос в лабораторию + SHA-256
Copy-Item ...\data\processed\euw1\*.parquet E:\Code\Portfolio\lol-ml-cpi-analyzer\data\ -Force
Copy-Item ...\snapshot_meta.json ...\data\ -Force
Copy-Item ...\validation_report.json ...\reports\validation_report.json -Force
Get-FileHash -Algorithm SHA256 ...

# ШАГ 3 — тесты до запуска: 147 passed, 1 skipped (52 с)

# ШАГ 4 — замороженный экзамен (16:25:53 MSK)
cd E:\Code\Portfolio\lol-ml-cpi-analyzer
python -m src.splits --data data\player_match.parquet

# ШАГ 3b — тесты после патча лаборатории: 147 passed, 1 skipped

# ШАГ 5 — первый реальный бенчмарк (16:37:37–16:41:46, 249 с)
python run_baseline.py --data data\player_match.parquet

# ШАГ 7 — Data Scaling Study (16:45:23–16:48:08, 165 с)
python run_scaling_study.py --data data\player_match.parquet --dataset-tag snap_4_2k --steps 500 1000
```

---

## 3. Снапшот и валидация (Этап 0)

### Файлы в `lol_datataker\data\processed\euw1\` (и скопированные в `ml data/`)

| Файл | Строк | Размер | SHA-256 |
|---|---:|---:|---|
| `player_match.parquet` | 55 300 (10 строк/матч) | 10 856 367 Б | `E746DDD2486AAC9E7B821CE82EB6B6E8CA1DA353A6A54D359A37E38499C32E20` |
| `match_10p.parquet` | 5 530 (1 строка = 10 ролей) | 4 364 999 Б | `27DDCBCF6E85A3013F7DDB6810B5D23DF432AD1B64E9784B6F5496B940FC208D` |
| `timeline_frames.parquet` | 1 659 730 | 20 761 278 Б | `78F834890B3399D0A7CC0E7E6AB775D3A60C0AFE449D9D52D85D5B10A9EE5C27` |
| `timeline_events.parquet` | 688 300 | 8 392 458 Б | `58E22F4C55CC99A66F0D764097C1783B28718025601E2853B0F0B98349A4A115` |
| `snapshot_meta.json` | — | 1 152 Б | `6124E2E00CDB0320676D1828F3E171983085F97B9AB7C6F50DE49E59AF26AB7F` |
| `validation_report.json` | — | 21 833 Б | `A8E6EC6E1795B366F492BAD3E2E2A65271270D5029D4EA4ED1547D104B728C69` |

`data\demo_player_match.parquet` не изменялся: SHA-256 до и после
`AE82564A260503EABA80AA116DE31A163CC9CB503F155DB6E314956E9175A9E5`.
Пересечение `match_id` реального датасета и demo — 0.

### `snapshot_meta.json`

- `timestamp` / `snapshot_timestamp`: `2026-12-21T13:20:24Z`
- `total_matches`: **5 530**
- `row_counts`: player_match 55 300; match_10p 5 530; timeline_frames 1 659 730; timeline_events 688 300
- `by_cohort`: stratified 4 424; stability 1 106
- `by_tier_label`: IRON 562, BRONZE 497, SILVER 551, GOLD 552, PLATINUM 575, EMERALD 560, DIAMOND 549, MASTER 565, GRANDMASTER 552, CHALLENGER 567
- `by_role`: TOP 11 060 (20,0%), JUNGLE 11 060 (20,0%), MID 11 058 (20,0%), BOTTOM 11 059 (20,0%), SUPPORT 11 060 (20,0%), **UNKNOWN 3 (0,0%)**
- `by_patch`: 16.24 — 3 961 (71,6%); 16.23 — 1 569 (28,4%)

### Итоги `validate_dataset.py` — **RESULT: FAIL (exit code 1)**

Проверки, которые прошли:
- `match_10p` duplicate match_id: 0; `player_match` без 10 строк на матч: 0;
  дубли `(match_id, puuid)`: 0; дубли `(match_id, participant_id)`: 0;
  дубли `(match_id, minute, participant_id)` в `timeline_frames`: 0;
- cross-table: `only_in_player_match=0`, `only_in_match_10p=0`, `matches_without_frames=0`,
  `frame_match_ids_without_players=0`, `event_match_ids_not_in_match_10p=0`;
- blue win rate 48,52%; распределение ролей ~20% на роль; 5 530 матчей только `euw1/europe`, патчи только 16.24/16.23.

**Ошибка (не скрыта):**
- `[ERROR] match_10p: 3 null values in 10 role-slot columns` → **FAIL**.
- `[WARN] player_match: roles outside TOP/JUNGLE/MID/BOTTOM/SUPPORT: UNKNOWN`.

Детали: 3 матча из 5 530 (0,05%) — обычные ranked solo queue (queue_id 420, длительность 676–1862 с),
в которых классификатор ролей экстрактора не определил роль одного игрока (`UNKNOWN`), из-за чего
в `match_10p` пусты role-slot колонки `blue_mid_*` (2 матча) и `red_bottom_*` (1 матч):
`EUW1_8055884077`, `EUW1_8059346348` (blue_mid), `EUW1_8081110657` (red_bottom) — всего 24 null-ячейки
в 16 колонках. Это не traceback и не падение кода; данные не редактировались и фильтром не «подчищались».
`lol_datataker` код не менялся. На baseline повлияло пренебрежимо (3 строки из 55 300), но в отчёте
зафиксировано; для будущих снапшотов стоит либо чинить классификатор ролей в data factory, либо
явно фильтровать такие матчи на этапе ETL (решение — за владельцем data factory).

Null-профиль `player_match` (14,50% ячеек): `*_at_31` ~60,8% (матчи короче 31 мин — ожидаемо),
`team_bounties_presence_pct` 16,67%, `item_2_completed_timestamp` 10,97%, `first_death_*` 2,09%,
`item_1_time_diff_vs_opp*` 1,51%, `item_1_completed_timestamp` 0,85%. `match_10p` и `timeline_frames`
null-ячеек не имеют (кроме 3 role-slot матчей выше). `timeline_events` — 23,97% (тип события-зависимые поля).

---

## 4. Pinned Eval Set (`configs/pinned_eval_ids.json`)

Создан `python -m src.splits --data data\player_match.parquet` в `2026-12-21T13:25:53Z`:
- `version` 1, `seed` 42; `targets`: test_matches 1000, val_matches 500, min_train_matches 300,
  stability_min_matches 20, stability_min_players 10.
- `test_match_ids`: **1000** (строго `stratified`, ровно по 100 матчей на каждый из 10 тиров;
  патчи 16.24 — 748, 16.23 — 252).
- `val_match_ids`: **500** (строго `stratified`, по 50 матчей на тир; 16.24 — 374, 16.23 — 126).
- `stability_match_ids`: **848** (матчи 34 игроков когорты `stability`, у которых ≥20 игр в когорте;
  патчи 16.24 — 563, 16.23 — 285; тиры: MASTER 122, PLATINUM 118, CHALLENGER 115, GRANDMASTER 111,
  IRON 90, GOLD 82, DIAMOND 62, SILVER 60, EMERALD 60, BRONZE 28).
- `train`: **3 182** матча (31 820 строк) = все остальные матчи (5 530 − 1 000 − 500 − 848).
- Пересечения: test∩val = 0, stability∩(test∪val) = 0, `disjoint check OK`.

Итог сплита: **train 3 182 матча / 31 820 строк, val 500 / 5 000, test 1 000 / 10 000,
stability 848 матчей / 8 480 строк (34 игрока)**.

Важные оговорки:
- В снапшоте когорта `stability` — 1 106 матчей. Из них **848** матчей (34 игрока с ≥20 играми) —
  это pinned stability-экзамен; **258 матчей** когорты `stability` от игроков с <20 играми попали в `train`
  (код `make_pinned_splits` исключает из train только `stability_match_ids`). Т.е. изолирован именно
  замороженный stability-экзамен (harness `stability_out_of_sample_check`: n_train 3182, n_stability 848,
  overlap 0, ok=true), а не вся когорта `stability` целиком.
- `stability` **предварительная**: всего 34 игрока (из 139 игроков `stability` в `crawl_progress` и 300
  в плане) и 848 матчей; split-half метрики на этом срезе — предварительные и шумные.
- Пиннинг stability произошёл сразу при создании (условие ready ≥10 игроков с ≥20 играми выполнено),
  поэтому по текущему коду `stability_match_ids` **зафиксированы навсегда** и при следующих снапшотах
  автоматически не расширятся (one-time fill срабатывает только если список был пуст). Для расширения
  stability-экзамена на 10k/20k потребуется осознанное решение/патч.

---

## 5. Изменения в коде лаборатории (согласованы с пользователем)

При проверке выяснилось, что `run_baseline.py` и `01_baseline_logreg_lgbm.py` использовали
`make_group_splits` (seed=42, 60/20/20 → train 3318 / val 1106 / test 1106 и stability 26 игроков / 777 строк
с пересечением train) и не читали `configs/pinned_eval_ids.json`; pinned-сплит применялся только в
`run_scaling_study.py`. По согласованию с пользователем внесён минимальный патч (тесты не менялись):

- `run_baseline.py`: добавлены `--split {auto,pinned,group}` (по умолчанию `auto`: pinned, если существует
  `pinned_eval_ids.json`, иначе старая группа) и `--pinned-path`; при pinned используется
  `make_pinned_splits` + `assert_pinned_disjoint` и `make_pinned_stability_eval` (min_matches=20 из targets);
  в harness передаётся `train_match_ids` для проверки отсутствия утечки stability в train.
- `01_baseline_logreg_lgbm.py`: принимает `PinnedSplit`, проверяет `assert_pinned_disjoint`,
  строит stability через `make_pinned_stability_eval` (min_matches из targets=20), пишет фактические
  `min_matches` в `resolved_config["stability"]`, передаёт `train_match_ids`.
- `src/evaluator.py` (`update_leaderboard`): upsert строки теперь по ключу
  `(model_name, experiment_name, тип источника demo/real)` — реальный прогон больше не затирает
  `SYNTHETIC DEMO` строки с тем же `model_name`, а CPI-reference из scaling study не затирает
  baseline CPI строку. Старые demo-строки сохранены.

Тесты `python -m pytest tests -q`: **147 passed, 1 skipped** до патча (52 с) и **147 passed, 1 skipped**
после патча (три полных прогона; один промежуточный прогон дал транзиентный FAILED
`test_validation_harness_run_with_tracker_and_no_plots`, повторные полные прогоны и изолированный запуск — passed).
Тесты не изменялись.

`run_baseline.py --help`-совместимость сохранена: без pinned-файла (demo) используется прежний `make_group_splits`
(это же покрывает `tests/test_baseline_pipeline.py`).

---

## 6. Результаты первого реального бенчмарка (Этап 1)

Данные: `data/player_match.parquet` (55 300 строк, 5 530 матчей, 36 806 уникальных игроков; dataset_tag `full`,
data_source `player_match.parquet` — реальные данные, НЕ SYNTHETIC DEMO). Сплит: Pinned Eval Set, seed 42.

| Модель | run_id | Report |
|---|---|---|
| `benchmark_0_cpi_heuristic` (Benchmark #0) | `20261221_133751_ca4901` | `experiments/20261221_133751_ca4901_benchmark_0_cpi_heuristic/report.md` |
| `baseline_logreg` | `20261221_133815_13da1a` | `experiments/20261221_133815_13da1a_baseline_logreg/report.md` |
| `baseline_lightgbm` | `20261221_134135_66962c` | `experiments/20261221_134135_66962c_baseline_lightgbm/report.md` |

Счётчики строк лидерборда (одинаковые у всех трёх, соответствуют pinned-сплиту):
`n_train_matches` 3182, `n_train_rows` 31820, `n_val_matches` 500, `n_test_matches` 1000,
`n_stability_players` 34, `n_test` (строк eval) 10000.

### Таблица метрик (5 групп, test = 1000 матчей / 10 000 строк)

| Группа | Метрика | CPI (Benchmark #0) | LogisticRegression | LightGBM |
|---|---|---:|---:|---:|
| 1. Win / калибровка | `win_roc_auc` | 0.7698 | **0.9849** | **0.9854** |
| | `win_logloss` | 0.5741 | 0.1573 | 0.1555 |
| | `win_brier` | 0.1954 | 0.0461 | 0.0479 |
| 2. Rank discrimination | `rank_spearman` | **0.1476** | 0.0570 | 0.0325 |
| | `adjacent_tier_auc` | **0.5157** | 0.5074 | 0.5040 |
| 3. Split-Half Stability | `split_half_r` | **0.7157** | 0.2020 | 0.0995 |
| | `split_half_spearman` | **0.7085** | 0.1694 | 0.1040 |
| 4. Teammate Independence | `teammate_corr` | 0.3650 | 0.9626 | 0.9704 |
| 5. Teacher Fidelity (Student) | `teacher_fidelity_r2` | — (нет teacher) | — (нет teacher) | — (нет teacher) |
| | `teacher_fidelity_spearman` | — (нет teacher) | — (нет teacher) | — (нет teacher) |

`teacher_fidelity_*` пусто у всех трёх — норма для не-Student моделей (`fidelity_reason = "no_teacher_scores"`).
Оценочная доля валидных CPI-строк и параметры Platt-калибровки — в `artifacts/calibration.json` и `metrics.json`.
Baseline-конфиги: LogReg `C=0.5, class_weight=balanced`, 84 признака (82 numeric + 2 categorical: position, champion),
OOF stability 5-fold match-grouped CV по всем 55 300 строкам; LightGBM 600 деревьев, lr=0.03, num_leaves=31, 84 признака.

---

## 7. Sanity Check метрик

1. **`win_roc_auc` ≥ 0.95 у ML-моделей — КРАСНЫЙ ФЛАГ (подтверждён).**
   Формально `resolved_columns` (84 признака) **не пересекаются** с `LEAKY_COLUMNS`/политиками
   `src/features.py` (`find_leaky_columns(resolved_columns) == []`), `assert_no_leaky_columns` проходит.
   Однако авто-отбор пропустил **финальные (end-of-game) статистики**, которых нет в `LEAKY_COLUMNS`:
   - LightGBM top-признаки (importance): `team_bounties_total` (152 910), `kda` (64 752),
     `turret_plates_taken` (55 215), `opp_turret_plates_taken` (35 431), `gpm` (32 938),
     `team_gold_pct` (32 883), `team_gold_diff_at_15` (26 205), `team_kill_bounties_total` (18 621),
     `duration_seconds` (17 209), `assists` (13 093), `kill_participation_pct` (11 444),
     `deaths_before_objective_60s` (8 166), `deaths_at_15` (7 602), `team_kills_at_15` (6 474),
     `damage_to_turrets` (5 260), `gold_diff_at_15` (5 150), `teammates_bounties_total` (5 143),
     `top/bottom/mid/jungle/support_gold_diff_at_15`, `first_death_seconds`, `kills`.
   - LogReg top-признаки (signed coef): `gpm` (+7.27), `team_gold_pct` (−6.48), `kda` (+1.54),
     `position_SUPPORT` (−1.34), `champion_Malzahar`, `assists` (+1.22), `damage_taken`,
     `team_kills_at_15`, `champion_Gragas`, `damage_taken_pct`, `kill_participation_pct`, `kills`,
     `deaths`, `opp_turret_plates_taken`.
   - Корреляции с `win` по датасету: `team_bounties_total` −0.547 (среднее у победителей 521 против
     1864 у проигравших), `team_kill_bounties_total` −0.545, `team_gold_diff_at_15` +0.526,
     `turret_plates_taken` +0.489, `kda` +0.458, `deaths` −0.368, `gpm` +0.343, `assists` +0.301,
     `team_kills_at_15` +0.360, `damage_to_turrets` +0.323, `gold_diff_at_15` +0.279.
   - Вывод: модели предсказывают **итог матча по финальному табло** (убийства/смерти/ассисты/KDA/GPM,
     баунти, плиты, урон, предметы — итоговые значения за весь матч), а не мастерство игрока.
     Это косвенная утечка финальных статов; `win_roc_auc` 0.985 — артефакт, а не качество скоринга.
     `*_at_15`/`_gold_diff_at_15` — снимок на 15-й минуте (менее утечковый, но сильно связан с исходом).
     Для Stage 2: расширить `LEAKY_COLUMNS` финальными агрегатами (или явно ограничить признаки
     ранними/каузальными событиями) и повторить бенчмарк.

2. **`teammate_corr` > 0.30 у ML-моделей — подтверждено (0.9626 LogReg, 0.9704 LightGBM).**
   Модель хвалит игрока за сильных тиммейтов: доминируют командные/тиммейт-признаки
   (`team_bounties_total`, `team_gold_pct`, `team_gold_diff_at_15`, `team_kills_at_15`,
   `teammates_bounties_total` и т.п.), и игроки победившей команды получают высокий скор независимо
   от личного вклада. У CPI `teammate_corr` = **0.3650** (на demo было 0.3170) — тоже выше 0.30,
   эвристика частично зависит от контекста команды, но на порядок слабее ML-моделей.

3. **Сравнение по 5 критериям:**
   - win-метрики (AUC/LogLoss/Brier): ML-модели «лучше» (0.985/0.156–0.157/0.046–0.048 против
     0.770/0.574/0.195 у CPI), но выигрыш достигнут за счёт утечки финальных статов.
   - ранжирование: CPI лучше — `rank_spearman` 0.1476 против 0.0570/0.0325,
     `adjacent_tier_auc` 0.5157 против 0.5074/0.5040 (у всех близко к случайному 0.5).
   - Split-Half: CPI 0.7157/0.7085 против 0.2020/0.1694 (LogReg) и 0.0995/0.1040 (LightGBM);
     у ML-моделей скор игрока сильно «плавает» между чётными/нечётными играми (зависит от состава
     команды/исхода, а не от стабильного навыка); к тому же срез stability предварительный (34 игрока).
   - Teammate Independence: CPI 0.3650 существенно честнее, чем 0.9626/0.9704 у ML.
   - Teacher Fidelity: не применимо (нет Student-модели).
   Итог: на честных критериях (ранжирование, стабильность, независимость от тиммейтов) впереди CPI;
   win-метрики ML-моделей невалидны из-за утечки.

4. **Счётчики в новых строках** соответствуют pinned-сплиту: `n_train_matches` 3182,
   `n_val_matches` 500, `n_test_matches` 1000, `n_stability_players` 34 у всех трёх моделей;
   `stability_out_of_sample_check.ok = true` (0 пересечений stability с train).

5. AUC ML-моделей ожидаемо оказался выше CPI, но не из-за качества модели, а из-за финальных
   статистик в признаках; ничего не подгонялось.

---

## 8. Data Scaling Study (`snap_4_2k`, шаги 500 и 1000)

Команда: `python run_scaling_study.py --data data\player_match.parquet --dataset-tag snap_4_2k --steps 500 1000`.
`available_train = 3182`; выполнены шаги **[500, 1000]** и автоматически добавленный полный шаг **3182**
(`all_3182`), пропущенных шагов нет. CPI-reference выполнен один раз на том же pinned-экзамене.
Артефакты: `reports/scaling_snap_4_2k.csv`, `reports/figures/scaling_curves.png`, 7 записей в
`experiments/20261221_1345xx–1348xx_*` и в `reports/leaderboard.csv` / `docs/EXPERIMENTS_LOG.md`.
(Полная кривая 500→2500→5000→10000→14000 строится на снапшотах 10k/20k.)

| Модель (dataset_tag snap_4_2k) | n_train | win_roc_auc | win_logloss | win_brier | rank_spearman | split_half_r | teammate_corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| `logreg_snap_4_2k_n500` | 500 | 0.9816 | 0.1731 | 0.0503 | 0.0409 | 0.1475 | 0.9588 |
| `lightgbm_snap_4_2k_n500` | 500 | 0.9725 | 0.2357 | 0.0703 | 0.0345 | 0.0040 | 0.9556 |
| `logreg_snap_4_2k_n1000` | 1000 | 0.9838 | 0.1619 | 0.0471 | 0.0538 | 0.1706 | 0.9587 |
| `lightgbm_snap_4_2k_n1000` | 1000 | 0.9789 | 0.1916 | 0.0596 | 0.0378 | 0.0008 | 0.9623 |
| `logreg_snap_4_2k_all_3182` | 3182 | 0.9849 | 0.1573 | 0.0461 | 0.0570 | 0.1953 | 0.9626 |
| `lightgbm_snap_4_2k_all_3182` | 3182 | 0.9854 | 0.1555 | 0.0479 | 0.0325 | 0.0454 | 0.9704 |
| `benchmark_0_cpi_heuristic` (reference) | 3182 | 0.7698 | 0.5741 | 0.1954 | 0.1476 | 0.7157 | 0.3650 |

Примечания: кривые win-метрик растут с объёмом train (в т.ч. из-за утечки финальных статов);
`split_half_r` у scaling-моделей чуть отличается от baseline на 3182, т.к. scaling предсказывает
pinned stability-матчи одним моделью, обученной на train (`out_of_sample_pinned_stability`), а baseline
считает 5-fold OOF по всем строкам. В scaling `config.json` поле `stability.min_matches` = 25
(из исходного конфига, пре-существующее поведение `run_scaling_study.py`), фактически же используется
pinned stability split (min_matches=20, 34 игрока, 848 матчей).

---

## 9. Ограничения, риски и что осталось

- **Утечка финальных статов** (`win_roc_auc` 0.985, `teammate_corr` 0.96–0.97): политика `LEAKY_COLUMNS`
  не покрывает end-of-game агрегаты (`kda`, `gpm`, `assists`, `kills`, `deaths`, `cs`, `damage_*`,
  `turret_plates_taken`, `team_bounties_*`, `team_gold_pct`, `item0..7` и т.п.). Нужен Stage 2:
  расширить анти-лизинг и/или перейти на каузальные ранне-игровые/роле-относительные признаки.
- **Stability предварительная:** 34 игрока / 848 матчей (из 139 `stability`-игроков в `crawl_progress`
  и цели 300); pinned stability зафиксирована на этом срезе и сама не расширится; 258 матчей когорты
  `stability` от игроков с <20 играми лежат в train. `split_half_*` на этом срезе — предварительные.
- **Валидация данных:** `validate_dataset.py` вернул FAIL из-за 3 матчей с ролью `UNKNOWN`
  (24 null-ячейки в `match_10p`); данные не правились, код data factory не менялся.
- **Teacher fidelity** пусто (Student ещё не обучался — Stage 3).
- **Scaling study** выполнен только для 500/1000/3182 на снапшоте 5 530; полная кривая — на 10k/20k.
- **Демо-строки** в `reports/leaderboard.csv` (3 шт.) и `docs/EXPERIMENTS_LOG.md` сохранены и отличимы
  по `data_source = demo_player_match.parquet (SYNTHETIC DEMO)` / пометке `SYNTHETIC DEMO`.
- Краулер продолжает докачку до 20 000; на момент конца работ в raw_cache уже >5 597 матчей.

### Следующие шаги

1. Stage 2: пересмотреть анти-лизинг (финальные статы → запрещены), оставить ранние/каузальные признаки
   (события до 15 мин, роле-относительные перцентили внутри матча, diff к оппоненту), повторить baseline
   на том же pinned-экзамене (не меняя `configs/pinned_eval_ids.json`).
2. Решить с data factory, что делать с 3 матчами `UNKNOWN`-роль (фильтр или фикс классификатора ролей).
3. По мере докачки базы: обновлять test/val нельзя (заморожены); для stability — осознанно решить,
   как расширять pinned stability (сейчас 848 матчей / 34 игрока) на 10k/20k.
4. На снапшотах 10k/20k построить полную scaling-кривую 500→2500→5000→10000→14000.

---

## 10. Созданные / изменённые файлы

**Код лаборатории (изменено, согласовано):**
- `run_baseline.py`
- `01_baseline_logreg_lgbm.py`
- `src/evaluator.py`

**Новые данные/конфиги/отчёты (в git):**
- `configs/pinned_eval_ids.json`
- `data/snapshot_meta.json`
- `reports/validation_report.json`
- `docs/STAGE1_REAL_BASELINE_REPORT.md` (этот файл)
- `docs/EXPERIMENT_PLAN.md` (обновлены отметки Stage 1)
- `data/README.md` (дополнено описание реального датасета)
- `reports/scaling_snap_4_2k.csv`
- `reports/figures/scaling_curves.png`
- `reports/leaderboard.csv` (изменён: +10 реальных строк, 3 demo сохранены)
- `docs/EXPERIMENTS_LOG.md` (изменён: +10 реальных строк, 3 demo сохранены)
- `reports/figures/00_cpi_benchmark/*.png`, `reports/figures/01_baseline_logreg_lgbm/*.png` (перегенерированы реальными прогонами)
- `experiments/20261221_133751_ca4901_benchmark_0_cpi_heuristic/`
- `experiments/20261221_133815_13da1a_baseline_logreg/`
- `experiments/20261221_134135_66962c_baseline_lightgbm/`
- `experiments/20261221_134541_b346c8_logreg_snap_4_2k_n500/`
- `experiments/20261221_134611_4ebbdf_lightgbm_snap_4_2k_n500/`
- `experiments/20261221_134616_23fcad_logreg_snap_4_2k_n1000/`
- `experiments/20261221_134650_066d4e_lightgbm_snap_4_2k_n1000/`
- `experiments/20261221_134657_946a1b_logreg_snap_4_2k_all_3182/`
- `experiments/20261221_134752_4f3a6a_lightgbm_snap_4_2k_all_3182/`
- `experiments/20261221_134803_2776f2_benchmark_0_cpi_heuristic/`

**Локальные данные (НЕ в git, игнорируются `.gitignore`):**
- `data/player_match.parquet`, `data/match_10p.parquet`, `data/timeline_frames.parquet`,
  `data/timeline_events.parquet`; `*.joblib`, `experiments/**/artifacts/*.parquet`.
- В `lol_datataker`: `data/processed/euw1/{player_match,match_10p,timeline_frames,timeline_events}.parquet`,
  `snapshot_meta.json`, `validation_report.json`. Код `lol_datataker` не изменялся, git не трогали.

## 11. Воспроизводимость

- Датасет: `data/player_match.parquet`, SHA-256 `E746DDD2486AAC9E7B821CE82EB6B6E8CA1DA353A6A54D359A37E38499C32E20`,
  `data/snapshot_meta.json` SHA-256 `6124E2E00CDB0320676D1828F3E171983085F97B9AB7C6F50DE49E59AF26AB7F`.
- Pinned exam: `configs/pinned_eval_ids.json` (seed 42, 1000 test / 500 val / 848 stability, 3182 train).
- Базовый коммит кода до Stage 1: `d86087c`; изменения Stage 1 и артефакты — в коммите
  `Stage 1: first real-data baseline on snapshot (5530 matches) with pinned eval set`.
- Команды воспроизведения:
  ```powershell
  python -m pytest tests -q
  python run_baseline.py --data data\player_match.parquet
  python run_scaling_study.py --data data\player_match.parquet --dataset-tag snap_4_2k --steps 500 1000
  ```

---

# ПРИЛОЖЕНИЕ A. Полные данные прогонов

## A.1. Реестр всех 10 реальных прогонов (`reports/leaderboard.csv`, всего 13 строк = 3 demo + 10 реальных)

Все реальные строки: `data_source = player_match.parquet` (не SYNTHETIC DEMO), `split_seed = 42`, `n_train_rows = 31820`, `n_val_matches = 500`, `n_test_matches = 1000`, `n_stability_players = 34`, `n_test = 10000` (строк eval), `teacher_fidelity_r2/spearman = null`.

```
ts_utc | run_id | experiment | model | tag | n_train | AUC | LogLoss | Brier | RankRho | AdjAUC | SHr | SHrho | Mate | report
2026-12-21T13:37:51Z | 20261221_133751_ca4901 | 00_cpi_benchmark | benchmark_0_cpi_heuristic | full | 3182 | 0.769799 | 0.574120 | 0.195350 | 0.147602 | 0.515706 | 0.715678 | 0.708480 | 0.365030 | experiments/20261221_133751_ca4901_benchmark_0_cpi_heuristic/report.md
2026-12-21T13:38:15Z | 20261221_133815_13da1a | 01_baseline_logreg_lgbm | baseline_logreg | full | 3182 | 0.984884 | 0.157303 | 0.046148 | 0.056987 | 0.507431 | 0.202008 | 0.169442 | 0.962581 | experiments/20261221_133815_13da1a_baseline_logreg/report.md
2026-12-21T13:41:35Z | 20261221_134135_66962c | 01_baseline_logreg_lgbm | baseline_lightgbm | full | 3182 | 0.985436 | 0.155470 | 0.047879 | 0.032547 | 0.504021 | 0.099547 | 0.104049 | 0.970375 | experiments/20261221_134135_66962c_baseline_lightgbm/report.md
2026-12-21T13:45:41Z | 20261221_134541_b346c8 | scaling_snap_4_2k | logreg_snap_4_2k_n500 | snap_4_2k | 500 | 0.981591 | 0.173077 | 0.050273 | 0.040861 | 0.505759 | 0.147476 | 0.129412 | 0.958752 | experiments/20261221_134541_b346c8_logreg_snap_4_2k_n500/report.md
2026-12-21T13:46:11Z | 20261221_134611_4ebbdf | scaling_snap_4_2k | lightgbm_snap_4_2k_n500 | snap_4_2k | 500 | 0.972521 | 0.235655 | 0.070349 | 0.034523 | 0.504108 | 0.003993 | 0.032850 | 0.955550 | experiments/20261221_134611_4ebbdf_lightgbm_snap_4_2k_n500/report.md
2026-12-21T13:46:16Z | 20261221_134616_23fcad | scaling_snap_4_2k | logreg_snap_4_2k_n1000 | snap_4_2k | 1000 | 0.983814 | 0.161866 | 0.047118 | 0.053815 | 0.507144 | 0.170642 | 0.107410 | 0.958740 | experiments/20261221_134616_23fcad_logreg_snap_4_2k_n1000/report.md
2026-12-21T13:46:50Z | 20261221_134650_066d4e | scaling_snap_4_2k | lightgbm_snap_4_2k_n1000 | snap_4_2k | 1000 | 0.978935 | 0.191624 | 0.059576 | 0.037804 | 0.504456 | 0.000824 | 0.001070 | 0.962303 | experiments/20261221_134650_066d4e_lightgbm_snap_4_2k_n1000/report.md
2026-12-21T13:46:57Z | 20261221_134657_946a1b | scaling_snap_4_2k | logreg_snap_4_2k_all_3182 | snap_4_2k | 3182 | 0.984884 | 0.157303 | 0.046148 | 0.056987 | 0.507431 | 0.195307 | 0.131551 | 0.962581 | experiments/20261221_134657_946a1b_logreg_snap_4_2k_all_3182/report.md
2026-12-21T13:47:52Z | 20261221_134752_4f3a6a | scaling_snap_4_2k | lightgbm_snap_4_2k_all_3182 | snap_4_2k | 3182 | 0.985436 | 0.155470 | 0.047879 | 0.032547 | 0.504021 | 0.045371 | 0.071963 | 0.970375 | experiments/20261221_134752_4f3a6a_lightgbm_snap_4_2k_all_3182/report.md
2026-12-21T13:48:03Z | 20261221_134803_2776f2 | scaling_snap_4_2k | benchmark_0_cpi_heuristic | snap_4_2k | 3182 | 0.769799 | 0.574120 | 0.195350 | 0.147602 | 0.515706 | 0.715678 | 0.708480 | 0.365030 | experiments/20261221_134803_2776f2_benchmark_0_cpi_heuristic/report.md
```

Demo-строки (сохранены, `data_source = demo_player_match.parquet (SYNTHETIC DEMO)`):
- `20261220_212619_f464bf` benchmark_0_cpi_heuristic: AUC 0.763907, LogLoss 0.578171, Brier 0.197633, RankRho 0.734977, AdjAUC 0.609496, SHr 0.964271, SHrho 0.964300, Mate 0.316703
- `20261220_212621_1fd4df` baseline_logreg: AUC 0.995133, LogLoss 0.083595, Brier 0.023114, RankRho 0.171960, AdjAUC 0.512989, SHr 0.023646, SHrho 0.038942, Mate 0.941429
- `20261220_212624_baeed3` baseline_lightgbm: AUC 0.993238, LogLoss 0.103783, Brier 0.030003, RankRho 0.180885, AdjAUC 0.514602, SHr -0.005586, SHrho 0.006317, Mate 0.923692

## A.2. Детали baseline-прогонов (из `metrics.json` / `config.json` / `artifacts/`)

### 20261221_133751_ca4901_benchmark_0_cpi_heuristic
- timestamp UTC: 2026-12-21T13:37:51Z; note: Benchmark #0: copied CPI v2.0 heuristic; Platt calibration fitted on train only | data=player_match.parquet
- split: method=pinned_eval_set, seed=42, train=3182m/31820r, val=500m/5000r, test=1000m/10000r, stability=848m/8480r (players=34)
- stability cfg: min_matches=20, prediction_source=deterministic_heuristic_full_cohort, oof_n_splits=None, pinned_matches=848
- CPI calibration: method=platt_logistic_regression, C=1.0, fitted_on=train, fitted=True, coef=0.06961617425330385, intercept=-3.554683095182963, n_train_rows=31820; cpi_valid_rows=55300, cpi_nan_rows=0
- stability_out_of_sample_check: {"checked": true, "n_train_match_ids": 3182, "n_stability_match_ids": 848, "n_overlap": 0, "ok": true}
- stability_summary: {"n_players": 34, "n_rows": 956, "n_even": 484, "n_odd": 472, "min_matches": 20, "min_games_per_player": 20, "max_games_per_player": 32}
- rank: rank_level=player_role, n_rank_rows=10000, n_rank_players=8084, role_stratified=True, roles_used=['BOTTOM', 'JUNGLE', 'MID', 'SUPPORT', 'TOP']
- rank_spearman_by_role: {"TOP": 0.0725, "JUNGLE": 0.1694, "MID": 0.1428, "BOTTOM": 0.1316, "SUPPORT": 0.2216}
- adjacent_tier_pairs: {"1v2": 0.5236, "2v3": 0.5143, "3v4": 0.5075, "4v5": 0.5375, "5v6": 0.5043, "6v7": 0.5204, "7v8": 0.507, "8v9": 0.53, "9v10": 0.4967}
- teammate: {"n_pairs": 10000, "n_teammates": 4}; fidelity_reason=no_teacher_scores; win_reason=None
- figures: ['benchmark_0_cpi_heuristic_score_distribution', 'benchmark_0_cpi_heuristic_calibration', 'benchmark_0_cpi_heuristic_split_half', 'timeline_template']
- artifacts: {"predictions_test.parquet": "artifacts/predictions_test.parquet", "cpi_scores_all.parquet": "artifacts/cpi_scores_all.parquet", "split_summary.json": "artifacts/split_summary.json", "calibration.json": "artifacts/calibration.json"}

### 20261221_133815_13da1a_baseline_logreg
- timestamp UTC: 2026-12-21T13:38:15Z; note: Stage 1 baseline: LogisticRegression (C=0.5, class_weight=balanced), auto features minus leaky | data=player_match.parquet
- split: method=pinned_eval_set, seed=42, train=3182m/31820r, val=500m/5000r, test=1000m/10000r, stability=848m/8480r (players=34)
- stability cfg: min_matches=20, prediction_source=out_of_fold_group_kfold, oof_n_splits=5, pinned_matches=None
- train_roc_auc=0.988333; val_roc_auc=0.989623; n_features=84 (numeric=82, categorical=2); stability_oof_splits=5; stability_prediction_source=out_of_fold_group_kfold
- stability_out_of_sample_check: {"checked": true, "n_train_match_ids": 3182, "n_stability_match_ids": 848, "n_overlap": 0, "ok": true}
- stability_summary: {"n_players": 34, "n_rows": 956, "n_even": 484, "n_odd": 472, "min_matches": 20, "min_games_per_player": 20, "max_games_per_player": 32}
- rank: rank_level=player_role, n_rank_rows=10000, n_rank_players=8084, role_stratified=True, roles_used=['BOTTOM', 'JUNGLE', 'MID', 'SUPPORT', 'TOP']
- rank_spearman_by_role: {"TOP": 0.0722, "JUNGLE": 0.0702, "MID": 0.0324, "BOTTOM": 0.0449, "SUPPORT": 0.0652}
- adjacent_tier_pairs: {"1v2": 0.5098, "2v3": 0.5075, "3v4": 0.5151, "4v5": 0.5064, "5v6": 0.5081, "6v7": 0.5034, "7v8": 0.5104, "8v9": 0.4997, "9v10": 0.5065}
- teammate: {"n_pairs": 10000, "n_teammates": 4}; fidelity_reason=no_teacher_scores; win_reason=None
- model params: {"C": 0.5, "class_weight": "balanced", "max_iter": 2000, "solver": "lbfgs", "random_state": 42}
- features mode=auto, include=None, categorical=['position', 'champion'], extra_exclude=[], scale_numeric=True, one_hot_min_frequency=30; resolved_numeric=82, resolved_categorical=['position', 'champion']
- figures: ['baseline_logreg_score_distribution', 'baseline_logreg_calibration', 'baseline_logreg_split_half', 'baseline_logreg_top20_features', 'timeline_template']
- artifacts: {"predictions_test.parquet": "artifacts/predictions_test.parquet", "split_summary.json": "artifacts/split_summary.json", "validation_metrics.json": "artifacts/validation_metrics.json", "feature_importance.csv": "artifacts/feature_importance.csv", "stability_oof_predictions.parquet": "artifacts/stability_oof_predictions.parquet"}

### 20261221_134135_66962c_baseline_lightgbm
- timestamp UTC: 2026-12-21T13:41:35Z; note: Stage 1 baseline: LightGBM (600 trees, lr=0.03, num_leaves=31), auto features minus leaky | data=player_match.parquet
- split: method=pinned_eval_set, seed=42, train=3182m/31820r, val=500m/5000r, test=1000m/10000r, stability=848m/8480r (players=34)
- stability cfg: min_matches=20, prediction_source=out_of_fold_group_kfold, oof_n_splits=5, pinned_matches=None
- train_roc_auc=0.999636; val_roc_auc=0.986606; n_features=84 (numeric=82, categorical=2); stability_oof_splits=5; stability_prediction_source=out_of_fold_group_kfold
- stability_out_of_sample_check: {"checked": true, "n_train_match_ids": 3182, "n_stability_match_ids": 848, "n_overlap": 0, "ok": true}
- stability_summary: {"n_players": 34, "n_rows": 956, "n_even": 484, "n_odd": 472, "min_matches": 20, "min_games_per_player": 20, "max_games_per_player": 32}
- rank: rank_level=player_role, n_rank_rows=10000, n_rank_players=8084, role_stratified=True, roles_used=['BOTTOM', 'JUNGLE', 'MID', 'SUPPORT', 'TOP']
- rank_spearman_by_role: {"TOP": 0.0491, "JUNGLE": 0.0334, "MID": 0.0271, "BOTTOM": 0.0023, "SUPPORT": 0.0509}
- adjacent_tier_pairs: {"1v2": 0.507, "2v3": 0.5005, "3v4": 0.5113, "4v5": 0.4968, "5v6": 0.5085, "6v7": 0.5033, "7v8": 0.5109, "8v9": 0.4972, "9v10": 0.5007}
- teammate: {"n_pairs": 10000, "n_teammates": 4}; fidelity_reason=no_teacher_scores; win_reason=None
- model params: {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 31, "max_depth": -1, "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0, "n_jobs": -1, "random_state": 42, "verbose": -1}
- features mode=auto, include=None, categorical=['position', 'champion'], extra_exclude=[], scale_numeric=False, one_hot_min_frequency=30; resolved_numeric=82, resolved_categorical=['position', 'champion']
- figures: ['baseline_lightgbm_score_distribution', 'baseline_lightgbm_calibration', 'baseline_lightgbm_split_half', 'baseline_lightgbm_top20_features', 'timeline_template']
- artifacts: {"predictions_test.parquet": "artifacts/predictions_test.parquet", "split_summary.json": "artifacts/split_summary.json", "validation_metrics.json": "artifacts/validation_metrics.json", "feature_importance.csv": "artifacts/feature_importance.csv", "stability_oof_predictions.parquet": "artifacts/stability_oof_predictions.parquet"}

## A.3. Топ-20 признаков (`artifacts/feature_importance.csv`)

### 20261221_133815_13da1a_baseline_logreg (всего строк в файле: 275 — все one-hot/признаки)
```
rank | feature | importance | signed_importance
1 | gpm | 7.2692 | 7.2692
2 | team_gold_pct | 6.4811 | -6.4811
3 | kda | 1.5447 | 1.5447
4 | position_SUPPORT | 1.3385 | -1.3385
5 | champion_Malzahar | 1.3234 | 1.3234
6 | assists | 1.2190 | 1.2190
7 | damage_taken | 1.1609 | -1.1609
8 | team_kills_at_15 | 1.1253 | -1.1253
9 | champion_Gragas | 1.1144 | -1.1144
10 | damage_taken_pct | 1.0869 | 1.0869
11 | kill_participation_pct | 1.0802 | -1.0802
12 | kills | 1.0522 | 1.0522
13 | champion_Chogath | 0.9947 | 0.9947
14 | deaths | 0.9748 | -0.9748
15 | opp_turret_plates_taken | 0.9191 | -0.9191
16 | champion_Illaoi | 0.9131 | 0.9131
17 | cspm | 0.8755 | -0.8755
18 | champion_Teemo | 0.8754 | 0.8754
19 | duration_seconds | 0.8597 | 0.8597
20 | champion_Tristana | 0.8477 | -0.8477
```

### 20261221_134135_66962c_baseline_lightgbm (всего строк в файле: 275 — все one-hot/признаки)
```
rank | feature | importance | signed_importance
1 | team_bounties_total | 152909.6500 | 
2 | kda | 64752.3128 | 
3 | turret_plates_taken | 55214.6070 | 
4 | opp_turret_plates_taken | 35431.4162 | 
5 | gpm | 32938.0868 | 
6 | team_gold_pct | 32883.4166 | 
7 | team_gold_diff_at_15 | 26204.6800 | 
8 | team_kill_bounties_total | 18621.2949 | 
9 | duration_seconds | 17209.0579 | 
10 | assists | 13093.4649 | 
11 | kill_participation_pct | 11444.1539 | 
12 | deaths_before_objective_60s | 8165.5814 | 
13 | deaths_at_15 | 7602.4185 | 
14 | team_kills_at_15 | 6473.7412 | 
15 | damage_to_turrets | 5259.5127 | 
16 | gold_diff_at_15 | 5149.7425 | 
17 | teammates_bounties_total | 5143.4527 | 
18 | top_gold_diff_at_15 | 4128.9015 | 
19 | team_bounties_with_me | 3910.8596 | 
20 | bottom_gold_diff_at_15 | 3876.5608 | 
```

## A.4. Полный список 84 признаков (`resolved_columns`, одинаков у LogReg и LightGBM)

```
position, champion, queue_id, duration_seconds, kills, deaths, assists, kda, kill_participation_pct, first_death_seconds, deaths_before_objective_60s, isolated_deaths, solo_deaths, solo_kills, first_blood_kill, first_blood_assist, first_blood_victim, deaths_by_enemy_jungler_at_15, gold_unspent_at_death_avg, bounties_collected, bounties_given, team_kill_bounties_total, teammates_bounties_total, teammates_bounties_with_me, teammates_bounties_without_me, team_bounties_with_me, team_bounties_without_me, team_bounties_presence_pct, team_kill_bounties_count, teammates_bounties_with_me_count, teammates_bounties_without_me_count, team_objective_bounties_total, team_bounties_total, turret_plates_taken, opp_turret_plates_taken, first_tower_kill, first_tower_assist, damage_to_turrets, damage_to_champions, damage_taken, team_damage_pct, damage_taken_pct, damage_self_mitigated, total_cc_dealt_sec, time_ccing_others, level_6_seconds, item_1_time_diff_vs_opp_sec, item0, item1, item2, item3, item4, item5, item6, item7, vision_score, control_wards_bought, wards_cleared, wards_placed, team_gold_pct, gpm, cs, cspm, primary_rune_id, kills_at_15, deaths_at_15, assists_at_15, opp_kills_at_15, opp_deaths_at_15, opp_assists_at_15, opp_kills_on_me_at_15, opp_kills_on_teammates_at_15, gold_diff_at_15, cs_diff_at_15, level_diff_at_15, team_kills_at_15, team_deaths_at_15, team_gold_diff_at_15, top_gold_diff_at_15, jungle_gold_diff_at_15, mid_gold_diff_at_15, bottom_gold_diff_at_15, support_gold_diff_at_15, reached_31m
```

Пересечение с `LEAKY_COLUMNS` / `is_leaky_column`: пусто (`find_leaky_columns(resolved_columns) == []`).

## A.5. Что лежит в каждом каталоге `experiments/<run_id>_<model>/`

- В git (коммит `cd851de`): `config.json`, `metrics.json`, `figures.json`, `report.md`, `artifacts/split_summary.json`; у baseline также `artifacts/calibration.json` (CPI), `artifacts/validation_metrics.json`, `artifacts/feature_importance.csv` (LogReg/LightGBM); у scaling — `artifacts/split_summary.json`.
- Только локально (игнорируются `.gitignore`, воспроизводимы запуском): `model.joblib`, `artifacts/predictions_test.parquet`, `artifacts/cpi_scores_all.parquet`, `artifacts/stability_oof_predictions.parquet`.
- Фигуры: `reports/figures/00_cpi_benchmark/` (score_distribution, calibration, split_half, timeline_template); `reports/figures/01_baseline_logreg_lgbm/` (score_distribution, calibration, split_half, top20_features для LogReg и LightGBM, leaderboard_comparison, timeline_template); `reports/figures/scaling_curves.png`.

## A.6. Окружение и воспроизводимость

- Python 3.11.9 (`C:\Users\Clepfeed\AppData\Local\Programs\Python\Python311\python.exe`), Windows/PowerShell; numpy 1.26.4, pandas 2.2.1, scikit-learn 1.5.2, lightgbm 4.7.0.
- Базовый коммит до Stage 1: `d86087c`; итоговый коммит Stage 1: `cd851de` (запушен в `origin/main`).
- `python -m pytest tests -q`: 147 passed, 1 skipped (до и после патча).
- Scaling study (`run_scaling_study.py`) не создаёт графиков по каждому прогону (figures: []), только общий `reports/figures/scaling_curves.png` и `reports/scaling_snap_4_2k.csv`.
- В `reports/validation_report.json` ключ `ok = false`, `errors = ["match_10p: 3 null values in 10 role-slot columns"]`, `warnings = ["player_match: roles outside TOP/JUNGLE/MID/BOTTOM/SUPPORT: UNKNOWN"]`, `missing_role_slots_match_10p = 3`, `unexpected_roles = [UNKNOWN]`; остальные integrity-счётчики нулевые.

## A.7. Времена выполнения (MSK)

- Снапшот: 16:20:23–16:24:02 (218,6 с); валидация: 16:24:11 (4,9 с).
- Pinned Eval Set: 16:25:53.
- Baseline: 16:37:37–16:41:46 (248,7 с); scaling study: 16:45:23–16:48:08 (165,1 с).
- Коммит `cd851de` и push: ~16:49–16:50; финальная проверка сырой БД на 16:57 — 6 188 матчей.
