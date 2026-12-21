# Notebooks

## `00_colab_setup_and_eda.ipynb`

Единый шаблон для Google Colab и локального Jupyter:

1. **Подключение воркспейса.** В Colab монтирует Google Drive и ищет
   `MyDrive/lol-ml-cpi-analyzer`; локально ищет `lol-ml-cpi-analyzer` или
   корень репозитория рядом с текущей папкой. Устанавливает `ML_LAB_ROOT`, `sys.path` и
   делает `chdir` в корень репозитория.
2. **Загрузка parquet.** `src.data.resolve_data_path()` находит реальный
   `player_match.parquet` (или синтетический demo). Чтение идёт через `polars`
   (`pl.read_parquet`), при его отсутствии — через `duckdb`
   (`read_parquet(?)`), и только потом через `pandas`/`pyarrow`. После чтения
   вызывается `adapt_schema`.
3. **EDA.** Размеры, матчи/игроки, доля побед, распределение рангов и когорт,
   пропуски, графики в `reports/figures/00_eda/`.
4. **Сплиты.** `make_group_splits` + `assert_group_disjoint` (проверка, что
   `match_id` не пересекаются) и `make_stability_eval`.
5. **Baseline.** Запускает `run_baseline.py` (Benchmark #0 CPI + LogReg +
   LightGBM), показывает `reports/leaderboard.csv` и графики.
6. **Evaluator.** Пример вызова `ValidationHarness.evaluate(...)` из ноутбука
   для произвольной модели.

### Локальный запуск

```bash
cd lol-ml-cpi-analyzer
pip install -r requirements.txt
# опционально: pip install jupyter
jupyter notebook notebooks/00_colab_setup_and_eda.ipynb
```

Если Jupyter не установлен, notebook можно выполнить через nbconvert
(`pip install nbconvert`):

```bash
jupyter nbconvert --to notebook --execute notebooks/00_colab_setup_and_eda.ipynb --output 00_colab_setup_and_eda.out.ipynb
```

### Google Colab

1. Загрузите папку `lol-ml-cpi-analyzer` в свой Google Drive:
   `MyDrive/lol-ml-cpi-analyzer` (вместе с `data/player_match.parquet`, если он есть).
2. Откройте `00_colab_setup_and_eda.ipynb` в Colab (File → Open notebook → Google Drive).
3. Выполните первую ячейку — Drive смонтируется, `ML_LAB` найдётся автоматически.
4. Если пакетов не хватает, раскомментируйте `%pip install -q ...` в ячейке установки.
5. Запустите остальные ячейки (Runtime → Run all).

> Если реального `player_match.parquet` нет, ноутбук и `run_baseline.py`
> автоматически создадут синтетический `data/demo_player_match.parquet` и
> явно пометят все результаты как `SYNTHETIC DEMO`.
