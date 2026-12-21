# Конфиги экспериментов

Все конфиги — YAML с четырьмя смысловыми блоками: `features`, `split`,
`model`, `stability` (плюс `experiment_name`, `model_name`, `note`).

| Файл | Назначение |
|---|---|
| `00_cpi_benchmark.yaml` | Benchmark #0 — эвристический CPI v2.0 + Platt-калибровка на train |
| `01_baseline_logreg.yaml` | Эксперимент 01 — LogisticRegression на чистых признаках |
| `01_baseline_lgbm.yaml` | Эксперимент 01 — LightGBM на тех же признаках и сплите |

## Ключевые поля

- `features.categorical` — колонки, которые кодируются OneHot (`position`, `champion`).
  Все остальные признаки выбираются автоматически из числовых/булевых колонок,
  **кроме** запрещённых (`src/features.py::LEAKY_COLUMNS`,
  см. `docs/ANTI_LEAKAGE_RULES.md`).
- `features.include` — необязательный явный список признаков; если указан, он
  всё равно проверяется на leaky-колонки и падает с `LeakageError`.
- `features.extra_exclude` — дополнительные колонки, которые нужно исключить.
- `split.test_size` — доля всех матчей в test (`GroupShuffleSplit` по `match_id`).
- `split.val_size` — доля оставшихся dev-матчей в val (`StratifiedGroupKFold`;
  `0.25` → 4 фолда → итог 60/20/20).
- `stability.min_matches` — минимум матчей у игрока когорты `stability`
  для участия в Split-Half тесте.
- `teammate.n_teammates` — сколько случайных тиммейтов усредняется в `teammate_corr`.

## Пример запуска с другим конфигом

```bash
python 01_baseline_logreg_lgbm.py \
  --logreg-config configs/01_baseline_logreg.yaml \
  --lgbm-config configs/01_baseline_lgbm.yaml
```

Чтобы добавить новую модель, скопируйте `01_baseline_logreg.yaml`, поменяйте
`model`/`model_type` и передайте её в `ValidationHarness.run(...)` из своего
скрипта `02_...py` (см. `README.md`).
