# Data

- `player_match.parquet` — **положите сюда реальный датасет** (схема: `docs/DATA_SCHEMA.md`).
  Он имеет приоритет над demo-файлом.
- `demo_player_match.parquet` — синтетическая замена, автоматически создаётся
  `src/data.py`, если реального файла нет. Все запуски на нём явно помечаются
  `SYNTHETIC DEMO` (в `leaderboard.csv`, `docs/EXPERIMENTS_LOG.md`, отчётах).

Альтернативные способы указать файл: `python run_baseline.py --data path/to/player_match.parquet`
или переменная окружения `LOL_PLAYER_MATCH_PARQUET`.
