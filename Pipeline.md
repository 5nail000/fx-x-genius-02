# Pipeline - Руководство по использованию проекта

Этот документ описывает полный пайплайн работы с проектом 007_FX_xGenius_02, от загрузки данных до обучения моделей.

---

## 📋 Содержание

1. [Подготовка окружения](#1-подготовка-окружения)
2. [Загрузка данных](#2-загрузка-данных)
3. [Агрегация тиков в бары](#3-агрегация-тиков-в-бары)
4. [Создание эксперимента](#4-создание-эксперимента)
5. [Обучение модели](#5-обучение-модели)
6. [Проверка результатов](#6-проверка-результатов)
7. [Создание снэпшотов](#7-создание-снэпшотов)

---

## 1. Подготовка окружения

### 1.1 Установка зависимостей

```bash
cd 007_FX_xGenius_02
pip install -r requirements.txt
```

### 1.2 Проверка структуры проекта

Убедитесь, что структура проекта создана:

```
007_FX_xGenius_02/
├── configs/
│   ├── base_config.yaml
│   └── experiments/
├── experiments/
├── data/
│   ├── raw/
│   │   ├── ticks/
│   │   └── bars/
│   └── processed/
├── cache/
│   ├── features/
│   ├── pipeline/
│   └── raw_data/
├── logs/
├── ideas/
└── src/
```

### 1.3 Настройка MT5

Убедитесь, что:
- MetaTrader 5 установлен
- Терминал запущен
- У вас есть доступ к историческим данным

Путь к терминалу можно указать в `configs/base_config.yaml` или передать через параметры командной строки.

---

## 2. Загрузка данных

### 2.1 Загрузка тиков из MT5

Загружает тики за указанное количество дней и сохраняет их в `data/raw/ticks/`.

**Команда:**

```bash
python scripts/load_ticks.py --symbol EURUSD --days 650 --terminal-path "C:/Program Files/Alpari MT5/terminal64.exe"
```

**Параметры:**
- `--symbol` - Символ (по умолчанию: EURUSD)
- `--days` - Количество дней для загрузки (по умолчанию: 650)
- `--terminal-path` - Путь к терминалу MT5 (опционально, можно указать в base_config.yaml)

**Что происходит:**
1. Инициализируется подключение к MT5
2. Загружаются тики за последние N дней
3. Данные сохраняются в `data/raw/ticks/EURUSD_ticks_YYYYMMDD_YYYYMMDD.parquet`
4. Если файл уже существует, данные загружаются из кэша

**Пример вывода:**

```
2025-01-27 10:00:00 - INFO - MT5 успешно инициализирован
2025-01-27 10:00:01 - INFO - Загрузка тиков EURUSD с 2024-04-15 00:00:00+00:00 по 2025-01-27 00:00:00+00:00
2025-01-27 10:05:23 - INFO - Тики сохранены: data/raw/ticks/EURUSD_ticks_20240415_20250127.parquet (1234567 тиков)
```

**Примечания:**
- Загрузка большого объема данных может занять время (650 дней ≈ 5-10 минут)
- Данные автоматически кэшируются, повторная загрузка будет быстрой
- Убедитесь, что у вас достаточно места на диске (1 день ≈ 5-10 MB)

---

## 3. Агрегация тиков в бары

### 3.1 Агрегация тиков в минутные бары

Преобразует тики в бары указанного таймфрейма и сохраняет их в `data/raw/bars/`.

**Команда:**

```bash
python scripts/aggregate_bars.py --symbol EURUSD --timeframe M1
```

**Параметры:**
- `--symbol` - Символ (по умолчанию: EURUSD)
- `--timeframe` - Таймфрейм: M1, M5, M15, H1 (по умолчанию: M1)
- `--ticks-file` - Путь к файлу с тиками (опционально, если не указан, используется последний файл)

**Что происходит:**
1. Загружаются тики из `data/raw/ticks/`
2. Тики агрегируются в бары указанного таймфрейма (OHLCV)
3. Данные сохраняются в `data/raw/bars/EURUSD_M1_YYYYMMDD_YYYYMMDD.parquet`
4. Если файл уже существует, данные загружаются из кэша

**Пример вывода:**

```
2025-01-27 10:10:00 - INFO - Загрузка тиков из data/raw/ticks/EURUSD_ticks_20240415_20250127.parquet...
2025-01-27 10:10:01 - INFO - Загружено тиков: 1234567
2025-01-27 10:10:05 - INFO - Агрегация тиков в бары M1...
2025-01-27 10:10:15 - INFO - Бары сохранены: data/raw/bars/EURUSD_M1_20240415_20250127.parquet (234567 баров)
```

**Примечания:**
- Агрегация может занять время для больших объемов данных
- Для обучения обычно используется M1 (1-минутные бары)
- Данные автоматически кэшируются

---

## 4. Создание эксперимента

### 4.1 Создание конфига эксперимента

Создайте файл конфигурации в `configs/experiments/exp_<название>_v<версия>.yaml`.

**Пример:** `configs/experiments/exp_first_stage_v01.yaml`

```yaml
experiment:
  name: "exp_first_stage_v01"
  description: "First attempt at two-stage architecture"
  created_at: "2025-01-27"
  created_by: "user"

data:
  symbol: "EURUSD"
  timeframe: "M1"
  data_days: 650
  use_ticks: true
  tick_aggregation: "1min"

labeling:
  atr_multiplier: 5
  look_ahead: 75
  min_pips: 15

stage1:
  features:
    type: "stage1"
  model:
    type: "xgb"
    params:
      objective: "binary:logistic"
      max_depth: 3
      learning_rate: 0.1
      n_estimators: 300
      early_stopping_rounds: 50
  threshold: 0.3
  balance_method: "combined"
  target_size: 10000

stage2:
  features:
    type: "full"
    include_multi_tf: true
  model:
    type: "xgb"
    params:
      objective: "multi:softprob"
      num_class: 4
      max_depth: 4
      learning_rate: 0.05
      n_estimators: 500
      early_stopping_rounds: 50
  balance_method: "combined"
  target_size: 5000

cache:
  enabled: true
  cache_features: true
  cache_pipeline: true
  cache_raw_data: true

validation:
  train_split: 0.7
  val_split: 0.15
  test_split: 0.15
```

### 4.2 Создание папки эксперимента

Создайте папку эксперимента вручную:

```bash
mkdir experiments/exp_first_stage_v01
```

Или папка будет создана автоматически при запуске обучения.

**Структура папки эксперимента:**

```
experiments/exp_first_stage_v01/
├── config.yaml              # Копия конфига
├── models/                   # Обученные модели
│   ├── stage1_model.joblib
│   ├── stage1_metadata.json
│   ├── stage2_model.joblib
│   └── stage2_metadata.json
├── metrics/                  # Метрики обучения
│   ├── stage1_metrics.json
│   └── stage2_metrics.json
├── logs/                     # Логи эксперимента
│   └── training_YYYYMMDD_HHMMSS.log
└── snapshots/                # Снэпшоты
    └── snapshot_*.json
```

---

## 5. Обучение модели

### 5.1 Запуск обучения

**Команда:**

```bash
python scripts/train_cascade.py --experiment exp_first_stage_v01
```

**Параметры:**
- `--experiment` - Имя эксперимента (обязательно)
- `--config` - Путь к конфигу (опционально, по умолчанию: `configs/experiments/{experiment}.yaml`)
- `--stage1-only` - Обучить только Stage 1, пропустить Stage 2 (опционально)

**Что происходит:**

1. **Загрузка конфига** - Загружается конфигурация эксперимента
2. **Создание папки эксперимента** - Создается структура папок
3. **Загрузка данных** - Загружаются бары из кэша или генерируются из тиков
4. **Генерация лейблов** - Создаются лейблы на основе ATR и look_ahead
5. **Генерация фичей Stage 1** - Создаются фичи для Market Activity Detector
6. **Обучение Stage 1** - Обучается binary модель для определения наличия сигнала
7. **Генерация фичей Stage 2** - Создаются фичи для Signal Classifier (только для signal строк) *(пропускается при `--stage1-only`)*
8. **Обучение Stage 2** - Обучается multiclass модель для классификации типа сигнала *(пропускается при `--stage1-only`)*
9. **Сохранение моделей** - Модели и метрики сохраняются в папку эксперимента

**Режим `--stage1-only`:**

Если указан параметр `--stage1-only`, обучение останавливается после Stage 1:
- Stage 1 модель обучается и сохраняется
- Stage 2 полностью пропускается
- Полезно для быстрой проверки работы Stage 1 или когда Stage 2 не нужен

**Пример использования `--stage1-only`:**

```bash
python scripts/train_cascade.py --experiment exp_first_stage_v01 --stage1-only
```

**Пример вывода:**

```
2025-01-27 10:20:00 - INFO - ================================================================================
2025-01-27 10:20:00 - INFO - Запуск пайплайна обучения: exp_first_stage_v01
2025-01-27 10:20:00 - INFO - ================================================================================
2025-01-27 10:20:01 - INFO - Загрузка данных: EURUSD, M1, 650 дней
2025-01-27 10:20:01 - INFO - Загрузка данных из кэша: cache/raw_data/EURUSD_M1_650.parquet
2025-01-27 10:20:05 - INFO - Загружено данных: 234567 строк
2025-01-27 10:20:05 - INFO - Подготовка данных для Stage 1...
2025-01-27 10:20:05 - INFO - Генерация лейблов: atr_multiplier=5, look_ahead=75, min_pips=15
2025-01-27 10:20:15 - INFO - Распределение лейблов:
long         12345
short        12340
long_sl       5678
short_sl      5670
both_sl       1234
silence     198800
2025-01-27 10:20:15 - INFO - Генерация фичей Stage 1...
2025-01-27 10:20:30 - INFO - Сгенерировано фичей Stage 1: 24
2025-01-27 10:20:30 - INFO - ================================================================================
2025-01-27 10:20:30 - INFO - Обучение Stage 1 модели
2025-01-01 10:20:30 - INFO - ================================================================================
...
2025-01-27 11:00:00 - INFO - Stage 1 обучение завершено
2025-01-27 11:00:00 - INFO - Train F1: 0.8234, Val F1: 0.8156
2025-01-27 11:00:05 - INFO - Подготовка данных для Stage 2...
2025-01-27 11:00:05 - INFO - Signal строк для Stage 2: 45667
2025-01-27 11:00:10 - INFO - Генерация фичей Stage 2...
2025-01-27 11:00:45 - INFO - Сгенерировано фичей Stage 2: 156
2025-01-27 11:00:45 - INFO - ================================================================================
2025-01-27 11:00:45 - INFO - Обучение Stage 2 модели
2025-01-27 11:00:45 - INFO - ================================================================================
...
2025-01-27 11:30:00 - INFO - Stage 2 обучение завершено
2025-01-27 11:30:00 - INFO - Train F1 (weighted): 0.7456, Val F1 (weighted): 0.7321
2025-01-27 11:30:05 - INFO - ================================================================================
2025-01-27 11:30:05 - INFO - Пайплайн обучения завершен успешно!
2025-01-27 11:30:05 - INFO - ================================================================================
```

**Время выполнения:**
- Загрузка данных: 1-5 минут
- Генерация фичей Stage 1: 5-15 минут
- Обучение Stage 1: 10-30 минут
- Генерация фичей Stage 2: 10-20 минут *(только без `--stage1-only`)*
- Обучение Stage 2: 20-60 минут *(только без `--stage1-only`)*
- **Общее время (оба этапа): 1-2 часа** (зависит от объема данных и параметров модели)
- **Общее время (только Stage 1): 20-50 минут** (при использовании `--stage1-only`)

**Примечания:**
- Все промежуточные результаты кэшируются
- При повторном запуске с теми же параметрами используются кэшированные данные
- Логи сохраняются в `experiments/{experiment_name}/logs/`
- Модели сохраняются в `experiments/{experiment_name}/models/`

---

## 6. Проверка результатов

### 6.1 Просмотр метрик

Метрики сохраняются в JSON формате:

```bash
# Stage 1 метрики
cat experiments/exp_first_stage_v01/metrics/stage1_metrics.json

# Stage 2 метрики
cat experiments/exp_first_stage_v01/metrics/stage2_metrics.json
```

**Пример содержимого:**

```json
{
  "stage": 1,
  "created_at": "2025-01-27T11:00:00",
  "metrics": {
    "f1_score": 0.8156,
    "accuracy": 0.8234,
    "classification_report": {
      "0": {
        "precision": 0.85,
        "recall": 0.90,
        "f1-score": 0.87
      },
      "1": {
        "precision": 0.78,
        "recall": 0.70,
        "f1-score": 0.74
      }
    },
    "confusion_matrix": [[...], [...]]
  }
}
```

### 6.2 Просмотр логов

```bash
# Последний лог
tail -f experiments/exp_first_stage_v01/logs/training_*.log

# Или откройте файл в текстовом редакторе
notepad experiments/exp_first_stage_v01/logs/training_20250127_102000.log
```

### 6.3 Проверка моделей

Модели сохраняются в формате joblib:

```python
import joblib

# Загрузка Stage 1 модели
stage1_model = joblib.load('experiments/exp_first_stage_v01/models/stage1_model.joblib')

# Загрузка Stage 2 модели
stage2_model = joblib.load('experiments/exp_first_stage_v01/models/stage2_model.joblib')

# Загрузка метаданных
import json
with open('experiments/exp_first_stage_v01/models/stage1_metadata.json') as f:
    metadata = json.load(f)
    print(metadata['feature_names'])
```

---

## 7. Создание снэпшотов

### 7.1 Создание снэпшота вручную

Снэпшоты позволяют сохранить состояние эксперимента на определенном этапе.

**Создание через Python:**

```python
from src.training.experiment_manager import ExperimentManager

manager = ExperimentManager()
manager.create_snapshot(
    experiment_name="exp_first_stage_v01",
    snapshot_name="before_smote",
    description="Состояние до применения SMOTE",
    metadata={
        "stage1_f1": 0.8156,
        "stage2_f1": 0.7321
    }
)
```

**Или создайте JSON файл вручную:**

```bash
# Создайте файл experiments/exp_first_stage_v01/snapshots/snapshot_before_smote.json
```

### 7.2 Просмотр снэпшотов

```python
from src.training.experiment_manager import ExperimentManager

manager = ExperimentManager()

# Список снэпшотов
snapshots = manager.list_snapshots("exp_first_stage_v01")
print(snapshots)

# Загрузка снэпшота
snapshot = manager.load_snapshot("exp_first_stage_v01", "before_smote")
print(snapshot)
```

---

## 🔄 Типичный workflow

### Полный цикл от начала до конца:

```bash
# 1. Загрузка тиков
python scripts/load_ticks.py --symbol EURUSD --days 650

# 2. Агрегация в бары
python scripts/aggregate_bars.py --symbol EURUSD --timeframe M1

# 3. Создание конфига эксперимента
# (создайте configs/experiments/exp_my_experiment_v01.yaml)

# 4. Обучение модели
python scripts/train_cascade.py --experiment exp_my_experiment_v01

# 5. Проверка результатов
cat experiments/exp_my_experiment_v01/metrics/stage1_metrics.json
cat experiments/exp_my_experiment_v01/metrics/stage2_metrics.json
```

### Повторное обучение с другими параметрами:

```bash
# 1. Создайте новый конфиг
# configs/experiments/exp_my_experiment_v02.yaml

# 2. Запустите обучение
python scripts/train_cascade.py --experiment exp_my_experiment_v02

# Кэш фичей и данных будет переиспользован, если параметры совпадают
```

---

## ⚠️ Важные замечания

### Кэширование

- **Фичи кэшируются** по хешу параметров (data, features, labeling)
- **Pipeline кэшируется** по хешу всех параметров обработки
- **Сырые данные кэшируются** по символу, таймфрейму и количеству дней
- При изменении параметров кэш автоматически пересоздается

### Версионирование

- Каждый эксперимент в отдельной папке
- Легко откатиться к предыдущей версии
- Снэпшоты для промежуточных состояний

### Производительность

- Первый запуск может занять 1-2 часа
- Повторные запуски с теми же параметрами - 10-30 минут (благодаря кэшу)
- Используйте SSD для кэша для лучшей производительности

### Ошибки

- Все ошибки логируются в `experiments/{experiment_name}/logs/`
- Проверяйте логи при проблемах
- Убедитесь, что MT5 запущен и доступен при загрузке данных

---

## 📚 Дополнительная информация

- Подробная архитектура: `.cursor/plans/project_architecture_007_FX_xGenius_02.plan.md`
- README: `README.md`
- Конфигурация: `configs/base_config.yaml`

---

## 🆘 Поддержка

При возникновении проблем:

1. Проверьте логи в `experiments/{experiment_name}/logs/`
2. Убедитесь, что все зависимости установлены: `pip install -r requirements.txt`
3. Проверьте, что MT5 запущен и доступен
4. Проверьте наличие свободного места на диске
5. Убедитесь, что конфиг валиден (все обязательные поля заполнены)

