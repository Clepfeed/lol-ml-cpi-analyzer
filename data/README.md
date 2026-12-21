# Data

- `player_match.parquet` — **реальный датасет** (схема: `docs/DATA_SCHEMA.md`), приоритет над demo-файлом.
  Текущий снапшот: **5 530 матчей / 55 300 строк** (10 строк на матч), снят 21.12.2026
  16:20 MSK (`snapshot_timestamp` 2026-12-21T13:20:24Z) из `lol_datataker\data\raw\euw1\raw_cache.sqlite`
  через read-only `snapshot_extract.py`; сервер `euw1`, патчи 16.24/16.23, когорты stratified 4 424 /
  stability 1 106. SHA-256 `player_match.parquet`:
  `E746DDD2486AAC9E7B821CE82EB6B6E8CA1DA353A6A54D359A37E38499C32E20`.
  Метаданные снапшота — `data/snapshot_meta.json`, отчёт валидации — `reports/validation_report.json`,
  итоги Stage 1 — `docs/STAGE1_REAL_BASELINE_REPORT.md`.
  Сам `player_match.parquet` (как и `match_10p.parquet`, `timeline_frames.parquet`, `timeline_events.parquet`)
  в git не коммитится — он игнорируется `.gitignore` (Riot API policy + размер).
- `demo_player_match.parquet` — синтетическая замена (1 100 матчей / 11 000 строк), остаётся отдельно
  для smoke-проверок; автоматически используется `src/data.py`, только если реального файла нет.
  Все запуски на нём явно помечаются `SYNTHETIC DEMO` (в `leaderboard.csv`,
  `docs/EXPERIMENTS_LOG.md`, отчётах); реальные строки лидерборда имеют `data_source = player_match.parquet`.

Альтернативные способы указать файл: `python run_baseline.py --data path/to/player_match.parquet`
или переменная окружения `LOL_PLAYER_MATCH_PARQUET`.
