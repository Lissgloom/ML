# Справочник-шаблон: классификация

Пошаговый конструктор по всем этапам табличной классификации с краткой теорией, таблицами
выбора («ситуация → какой вариант брать») и короткими автономными ячейками под каждый сценарий.
Берите только те варианты, которые подходят под ваши данные.

## Содержание

1. [Окружение, воспроизводимость и базовые настройки](#1-окружение-воспроизводимость-и-базовые-настройки)
2. [Загрузка данных, очистка мусора и присоединение цели](#2-загрузка-данных-очистка-мусора-и-присоединение-цели)
3. [Роли полей, отрезание X и y, EDA и статистики](#3-роли-полей-отрезание-x-и-y-eda-и-статистики)
4. [Разбиение выборки на train и test](#4-разбиение-выборки-на-train-и-test)
5. [Фильтрация и обработка пропусков](#5-фильтрация-и-обработка-пропусков)
6. [Детекция выбросов и многомерных аномалий](#6-детекция-выбросов-и-многомерных-аномалий)
7. [Кодирование категорий, генерация признаков и масштабирование](#7-кодирование-категорий-генерация-признаков-и-масштабирование)
8. [Анализ зависимостей и отбор признаков](#8-анализ-зависимостей-и-отбор-признаков)
9. [Baseline, кросс-валидация, пул моделей и настройка гиперпараметров](#9-baseline-кросс-валидация-пул-моделей-и-настройка-гиперпараметров)
10. [Оценка на тесте, контроль переобучения, дисбаланс и SHAP](#10-оценка-на-тесте-контроль-переобучения-дисбаланс-и-shap)
11. [Сохранение модели, прогнозов и архива](#11-сохранение-модели-прогнозов-и-архива)

## 1. Окружение, воспроизводимость и базовые настройки

**Краткая теория:** воспроизводимость проекта обеспечивается тремя вещами — фиксацией зерна
генераторов случайных чисел (`SEED`), изоляцией окружения и контролем версий ключевых библиотек.

*Импортируем базовые библиотеки, фиксируем `SEED` и выносим все имена колонок и путей в константы сверху, чтобы не искать их по всему ноутбуку.*

```python
import importlib.metadata
import pickle
import random
import sys
import warnings
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

# Фиксация воспроизводимости
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 50)

# Быстрая проверка версий окружения
print("Python:", sys.version.split()[0])
for pkg in ["numpy", "pandas", "scikit-learn", "scipy"]:
    print(f"  {pkg}: {importlib.metadata.version(pkg)}")

# Константы задачи (подставьте свои имена)
DATA_PATH = "dataset.csv"
LABELS_PATH = "labels.csv"   # если целевая переменная лежит в отдельном файле
SEP_DATA = ","               # частые разделители: ",", ";", "\t", "$"
SEP_LABELS = ","             # у файла меток разделитель может отличаться

TARGET_COL = "target"        # имя целевой колонки (классы)
ID_COL = "record_id"         # идентификатор строки (или None)
GROUP_COL = "group_id"       # ключ группы/объекта для группового сплита (или None)
TIME_COL = "timestamp"       # колонка даты/времени для временного сплита (или None)
DROP_CLASSES = []            # классы для удаления (если нужно), напр. ["rare"]
```

## 2. Загрузка данных, очистка мусора и присоединение цели

| Ситуация | Какой вариант брать |
|---|---|
| Признаки и цель в одном `.csv` | **Вариант 2А** |
| Данные в Excel (`.xlsx`) | **Вариант 2Б** |
| Данные в `.parquet` или `.json` | **Вариант 2В** |
| Два `.csv` без общего ключа (идут построчно в одном порядке) | **Вариант 2Г** |
| Два `.csv` со склейкой по общему ключу `ID_COL` | **Вариант 2Д** |

**Краткая теория:** на этапе загрузки важно сразу проверить кодировку (`utf-8` / `cp1251`),
разделитель, пробелы в именах столбцов и скрытые пропуски (пустые строки, `"----"`, `"?"`).
Осторожно: если бинарный столбец использует `"+"` и `"-"` как валидные значения, не заменяйте
одиночный `"-"` на `NaN` по всей таблице — чистите его только в нужных колонках.

### Вариант 2А — один CSV-файл
*Читает CSV с учётом разделителя и типовых маркеров пропусков; убирает лишние пробелы из названий колонок.*

```python
NA_MARKERS = ["", " ", "----", "?", "NA", "N/A", "null", "None"]

# Если кириллица ломается — добавьте encoding="cp1251" или "utf-8-sig"
df = pd.read_csv(DATA_PATH, sep=SEP_DATA, na_values=NA_MARKERS, skipinitialspace=True)
df.columns = df.columns.str.strip()

print("Размер:", df.shape)
display(df.head())
```

### Вариант 2Б — файл Excel (.xlsx)
*Показывает список листов в книге и загружает нужный лист.*

```python
xls = pd.ExcelFile("dataset.xlsx")
print("Листы в книге:", xls.sheet_names)

df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
df.columns = df.columns.str.strip()
print("Размер:", df.shape)
display(df.head())
```

### Вариант 2В — файлы Parquet или JSON
*Запасной вариант для современных форматов выгрузки.*

```python
# Раскомментируйте нужный формат:
# df = pd.read_parquet("dataset.parquet")
# df = pd.read_json("dataset.json", lines=True)  # lines=True для JSONL
df.columns = df.columns.str.strip()
print("Размер:", df.shape)
```

### Вариант 2Г — два CSV-файла построчно (признаки + отдельный файл меток)
*Используйте, когда у файлов нет общего ID, но строки идут в строго одинаковом порядке (сверяем длины через `assert`).*

```python
NA_MARKERS = ["", " ", "----", "?", "NA", "N/A", "null", "None"]

df = pd.read_csv(DATA_PATH, sep=SEP_DATA, na_values=NA_MARKERS, skipinitialspace=True)
labels = pd.read_csv(LABELS_PATH, sep=SEP_LABELS, na_values=NA_MARKERS, skipinitialspace=True)

assert len(df) == len(labels), f"Разное число строк: {len(df)} и {len(labels)}"
df[TARGET_COL] = labels[TARGET_COL].values

print("Размер после объединения:", df.shape)
display(df.head())
```

### Вариант 2Д — два CSV-файла со склейкой по ключу `ID_COL`
*Безопасное объединение по ключу через `merge(..., how='left')` с проверкой потерь.*

```python
NA_MARKERS = ["", " ", "----", "?", "NA", "N/A", "null", "None"]

df_features = pd.read_csv(DATA_PATH, sep=SEP_DATA, na_values=NA_MARKERS, skipinitialspace=True)
labels = pd.read_csv(LABELS_PATH, sep=SEP_LABELS, na_values=NA_MARKERS, skipinitialspace=True)

df = df_features.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL, how="left")
print("Размер после merge:", df.shape, "| Без метки:", df[TARGET_COL].isna().sum())
display(df.head())
```

### Блок 2.1 — Первичный осмотр, чистка мусора, дубликатов и пустых меток
*Переводим пустые/мусорные строки в `NaN` (`regex=True`), проверяем типы, полные и частичные дубликаты, баланс классов и удаляем строки без цели.*

```python
# Пустые строки, "----", "?" -> NaN (для столбцов с валидным "-" используйте точечную замену)
df = df.replace(r"^\s*(?:----|-|\?)?\s*$", np.nan, regex=True)

# Если числовые колонки прочитались как строки из-за мусора — приведите явно:
# for col in ["col_1", "col_2"]:
#     df[col] = pd.to_numeric(df[col], errors="coerce")

print("Размер таблицы:", df.shape)
print("Полных дубликатов:", df.duplicated().sum())
if ID_COL and ID_COL in df.columns:
    print(f"Дубликатов по {ID_COL}:", df.duplicated(subset=[ID_COL]).sum())
df.info()

print("\nРаспределение целевого признака (включая NaN):")
display(df[TARGET_COL].value_counts(dropna=False))

# Строки без целевой метки нельзя использовать для обучения с учителем
before = len(df)
df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
print(f"Удалено строк без цели: {before - len(df)}")
```

## 3. Роли полей, отрезание X и y, EDA и статистики

**Краткая теория (типы признаков по семантике):**
- **Количественный непрерывный** (рост, вес, цена) → гистограммы, IQR/Z-score, скалирование, `log1p`.
- **Количественный дискретный** (число комнат, число покупок) → как число или биннинг.
- **Категориальный номинальный** (город, бренд — без порядка) → One-Hot / Frequency / Target Encoding.
- **Категориальный порядковый** (low < medium < high) → `OrdinalEncoder` с явным порядком.
- **Бинарный** (`+`/`-`, да/нет) → кодирование в `0` и `1`.
- **Временной (Datetime)** → извлечение компонент даты, циклическое `sin`/`cos`, лаги.

| Что нужно | Какой блок брать |
|---|---|
| Явно отрезать цель `y` и служебные ключи (`ID_COL`, `GROUP_COL`) | **Блок 3.1** |
| Автоматически определить числовые и категориальные признаки | **Вариант 3.2А** |
| Задать списки вручную (если коды категорий записаны числами) | **Вариант 3.2Б** |
| Словарь признаков, сводные статистики и базовые графики EDA | **Блок 3.3 и 3.4** |

### Блок 3.1 — Отрезание целевой переменной `y` и служебных ключей
*Идентификаторы нельзя отдавать в модель (они вызывают переобучение), но мы сохраняем их в `service_cols` для сплита и итогового экспорта.*

```python
service_cols = [c for c in [ID_COL, GROUP_COL] if c and c in df.columns]
service_cols = list(dict.fromkeys(service_cols))

X = df.drop(columns=[TARGET_COL] + service_cols)
y = df[TARGET_COL].copy()

print("X:", X.shape, "| y:", y.shape, "| Служебные поля:", service_cols)
```

### Вариант 3.2А — Автоматическое разделение на числовые и категориальные
*Подходит, если типы данных в таблице уже соответствуют смыслу колонок.*

```python
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
feature_cols = num_cols + cat_cols

print(f"Числовые ({len(num_cols)}):", num_cols)
print(f"Категориальные ({len(cat_cols)}):", cat_cols)
```

### Вариант 3.2Б — Ручное разделение колонок по семантике
*Используйте, если в датасете есть числовые коды категорий (0/1/2), порядковые признаки или даты.*

```python
num_cols = ["feature_num_1", "feature_num_2"]
cat_cols = ["feature_cat_1", "feature_code_1"]
feature_cols = num_cols + cat_cols

X = df[feature_cols].copy()
for col in num_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")
for col in cat_cols:
    X[col] = X[col].astype("object")
```

### Блок 3.3 — Фиксация таблицы, словарь признаков и расширенные статистики
*Собираем упорядоченную таблицу `dataset`, таблицу-словарь ролей и описательные статистики с долей пропусков и асимметрией.*

```python
ordered_cols = service_cols + feature_cols + [TARGET_COL]
dataset = df[ordered_cols].copy()

# Заполните словарь пояснениями для отчёта (единицы измерения, диапазон)
descriptions = {
    # "col_name": "Описание поля и единицы измерения",
}
roles = {
    **{c: "Ключ / группа" for c in service_cols},
    **{c: "Числовой признак" for c in num_cols},
    **{c: "Категориальный признак" for c in cat_cols},
    TARGET_COL: "Целевая переменная",
}

field_dict = pd.DataFrame({
    "Поле": dataset.columns,
    "Описание / перевод": [descriptions.get(c, "") for c in dataset.columns],
    "Тип": dataset.dtypes.astype(str).values,
    "Назначение": [roles[c] for c in dataset.columns],
    "Уникальных": [dataset[c].nunique() for c in dataset.columns],
})
display(field_dict)

stats = dataset.describe(include="all").T
stats["missing_cnt"] = dataset.isna().sum()
stats["missing_pct"] = (dataset.isna().mean() * 100).round(2)
stats["n_unique"] = dataset.nunique()
if num_cols:
    stats.loc[num_cols, "skew"] = dataset[num_cols].skew().round(2)
display(stats)
```

### Блок 3.4 — Быстрый визуальный EDA (цель, числовые гистограммы, категории)
*Помогает ещё до сплита увидеть перекосы распределений, редкие категории и грубые выбросы.*

```python
# Баланс классов целевой переменной
plt.figure(figsize=(7, 3.5))
sns.countplot(x=y, order=y.value_counts().index)
plt.title(f"Распределение классов ({TARGET_COL})")
plt.xticks(rotation=25)
plt.tight_layout()
plt.show()

# Гистограммы первых 6 числовых признаков
if num_cols:
    dataset[num_cols[:6]].hist(figsize=(12, 6), bins=20, edgecolor="black")
    plt.suptitle("Распределения числовых признаков", y=1.02)
    plt.tight_layout()
    plt.show()

# Столбчатые графики первых 4 категориальных признаков (с <= 15 категориями)
plot_cats = [c for c in cat_cols if dataset[c].nunique() <= 15][:4]
if plot_cats:
    fig, axes = plt.subplots(1, len(plot_cats), figsize=(4 * len(plot_cats), 3.5))
    axes = [axes] if len(plot_cats) == 1 else axes
    for col, ax in zip(plot_cats, axes):
        sns.countplot(x=dataset[col], ax=ax)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.show()
```

## 4. Разбиение выборки на train и test

**Краткая теория (золотое правило защиты от Data Leakage):** разбиение выполняется **строго ДО**
импутации пропусков, кодирования, поиска выбросов и скалирования. Если посчитать медиану или
границы выбросов по всей таблице сразу, информация о `test` «протечёт» в `train` и метрики
будут искусственно завышены. Полные дубликаты убираем до сплита, чтобы копии не попали в обе части.

| Ситуация | Какой вариант брать | Как обосновать выбор |
|---|---|---|
| Независимые строки (i.i.d.), классы сбалансированы | **Вариант 4А — Случайное** | Наблюдения независимы, случайный сплит 80/20 даёт несмещённую оценку |
| Дисбаланс классов или редкие классы (стандарт) | **Вариант 4Б — Стратифицированное** | Сохраняет исходные пропорции всех классов в `train` и `test` |
| У одного объекта/клиента много строк (`GROUP_COL`) | **Вариант 4В — Групповое** | Исключает утечку по сущности: один объект не попадёт и в `train`, и в `test` |
| Есть группы (`GROUP_COL`) И важен баланс классов | **Вариант 4Г — Стратифицированное групповое** | Не делит группы и одновременно выравнивает доли классов |
| Есть время события (`TIME_COL`), прогноз в будущее | **Вариант 4Д — Временное** | Обучение на прошлом, тест на будущем — запрещено перемешивать |
| Нужна отдельная валидация (подбор порога / early stopping) | **Вариант 4Е — Train / Val / Test (60/20/20)** | Подбираем порог на `val`, а `test` остаётся полностью нетронутым |

*Удаляем полные дубликаты до разбиения, чтобы одинаковые строки не попали одновременно в `train` и `test`.*

```python
before = len(dataset)
dataset = dataset.drop_duplicates().reset_index(drop=True)
print(f"Удалено полных дубликатов до сплита: {before - len(dataset)}")
```

### Вариант 4А — Случайное разбиение (80/20)
*Подходит для независимых наблюдений без сильного перекоса цели.*

```python
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    dataset, test_size=0.2, random_state=SEED, shuffle=True
)
print("train:", train_df.shape, "| test:", test_df.shape)
```

### Вариант 4Б — Стратифицированное разбиение (`stratify=y`)
*Обязательно при дисбалансе классов — гарантирует, что редкие классы попадут в тест в той же доле.*

```python
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    dataset, test_size=0.2, random_state=SEED, stratify=dataset[TARGET_COL]
)
print("train:", train_df.shape, "| test:", test_df.shape)
```

### Вариант 4В — Групповое разбиение (`GroupShuffleSplit`)
*Целиком отправляет все записи одного `GROUP_COL` либо в `train`, либо в `test`.*

```python
from sklearn.model_selection import GroupShuffleSplit

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
train_idx, test_idx = next(
    splitter.split(dataset, y=dataset[TARGET_COL], groups=dataset[GROUP_COL])
)

train_df = dataset.iloc[train_idx].copy()
test_df = dataset.iloc[test_idx].copy()
print("train:", train_df.shape, "| test:", test_df.shape)
print("Пересечение групп (должно быть 0):", len(set(train_df[GROUP_COL]) & set(test_df[GROUP_COL])))
```

### Вариант 4Г — Стратифицированное групповое разбиение (`StratifiedGroupKFold`)
*Одновременно не разрывает группы и сохраняет пропорции классов (`n_splits=5` даёт ~80/20).*

```python
from sklearn.model_selection import StratifiedGroupKFold

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(
    sgkf.split(dataset, y=dataset[TARGET_COL], groups=dataset[GROUP_COL])
)

train_df = dataset.iloc[train_idx].copy()
test_df = dataset.iloc[test_idx].copy()
print("train:", train_df.shape, "| test:", test_df.shape)
print("Пересечение групп (должно быть 0):", len(set(train_df[GROUP_COL]) & set(test_df[GROUP_COL])))
```

### Вариант 4Д — Временное разбиение (без перемешивания)
*Сортируем по времени и режем по границе 80/20 (или по конкретной дате отсечки).*

```python
dataset_sorted = dataset.sort_values(TIME_COL).reset_index(drop=True)
split_idx = int(len(dataset_sorted) * 0.8)

train_df = dataset_sorted.iloc[:split_idx].copy()
test_df = dataset_sorted.iloc[split_idx:].copy()
print("train:", train_df.shape, "| test:", test_df.shape)
```

### Вариант 4Е — Тройное разбиение Train / Val / Test (60/20/20)
*Нужно, если вы подбираете порог вероятности или используете early stopping, не прикасаясь к `test`.*

```python
from sklearn.model_selection import train_test_split

train_val_df, test_df_3way = train_test_split(
    dataset, test_size=0.2, random_state=SEED, stratify=dataset[TARGET_COL]
)
train_df_3way, val_df_3way = train_test_split(
    train_val_df, test_size=0.25, random_state=SEED, stratify=train_val_df[TARGET_COL]
)
print("train / val / test:", train_df_3way.shape, val_df_3way.shape, test_df_3way.shape)
```

### Проверка баланса классов и выделение `X_train`, `X_test`, `y_train`, `y_test`
*Убеждаемся, что доли классов в `train` и `test` близки, и фиксируем рабочие матрицы.*

```python
balance = pd.DataFrame({
    "train_%": (train_df[TARGET_COL].value_counts(normalize=True) * 100).round(2),
    "test_%": (test_df[TARGET_COL].value_counts(normalize=True) * 100).round(2),
})
display(balance)

X_train = train_df[feature_cols].copy()
X_test = test_df[feature_cols].copy()
y_train = train_df[TARGET_COL].copy()
y_test = test_df[TARGET_COL].copy()
```

## 5. Фильтрация и обработка пропусков

**Краткая теория (механизмы пропусков по Рубину):**
- **MCAR** (совершенно случайно — сбой датчика): удаление строк не смещает выборку, подходит медиана/среднее.
- **MAR** (случайно — зависит от других признаков): лучше всего работают многомерные методы (**KNN**, **MICE**).
- **MNAR** (не случайно — люди скрывают высокий/нулевой доход): обычное заполнение смещает оценку, **обязательно добавляйте бинарный индикатор пропуска `is_missing`**.

| Ситуация | Какой вариант брать |
|---|---|
| Столбец пуст на >60% или пропусков единицы (MCAR) | **Вариант 5.2А — Удаление** |
| Нужен быстрый, устойчивый к выбросам способ (числа → медиана, категории → мода) | **Вариант 5.2Б — Статистическая импутация** |
| Пропуск сам несёт смысл (MNAR) | **Вариант 5.2В — Индикатор пропуска (`is_missing`)** |
| Сильные связи между признаками (MAR), нужно точное восстановление | **Вариант 5.2Г — Машинные методы (KNN / MICE)** |
| Временные ряды с упорядоченными замерами | **Вариант 5.2Д — `ffill` / `bfill` / интерполяция** |
| Нужно экспериментально доказать выбор метода | **Блок 5.2Е — Сравнение ошибок на скрытых значениях** |

### 5.1 Фильтрация строк и дубликатов
*Выполняем фильтрацию отдельно на `train` и `test`, чтобы `X` и `y` оставались строго синхронизированы.*

```python
# Удаление ненужных классов из списка DROP_CLASSES
if DROP_CLASSES:
    train_df = train_df[~train_df[TARGET_COL].isin(DROP_CLASSES)].copy()
    test_df = test_df[~test_df[TARGET_COL].isin(DROP_CLASSES)].copy()

# Вариант удаления по подстроке (если в названиях классов есть вариации):
# mask_tr = train_df[TARGET_COL].astype(str).str.contains("keyword", case=False, na=False)
# mask_te = test_df[TARGET_COL].astype(str).str.contains("keyword", case=False, na=False)
# train_df, test_df = train_df[~mask_tr].copy(), test_df[~mask_te].copy()

train_df = train_df.drop_duplicates().reset_index(drop=True)
test_df = test_df.drop_duplicates().reset_index(drop=True)
X_train, X_test = train_df[feature_cols].copy(), test_df[feature_cols].copy()
y_train, y_test = train_df[TARGET_COL].copy(), test_df[TARGET_COL].copy()
print("После фильтрации — train:", X_train.shape, "| test:", X_test.shape)
```

### 5.2 Диагностика пропусков на `train`
*Считаем долю пропусков по каждому признаку и строим наглядный график.*

```python
missing_tbl = pd.DataFrame({
    "missing_cnt": X_train.isna().sum(),
    "missing_pct": (X_train.isna().mean() * 100).round(2),
}).sort_values("missing_cnt", ascending=False)
missing_only = missing_tbl[missing_tbl["missing_cnt"] > 0]
display(missing_only)

if not missing_only.empty:
    missing_only["missing_pct"].plot.barh(figsize=(7, 3), title="Доля пропусков на train (%)")
    plt.xlabel("% пропусков")
    plt.tight_layout()
    plt.show()
```

#### Вариант 5.2А — Удаление почти пустых столбцов (>60%) или строк
*Порог всегда оценивается по `train`, после чего те же столбцы удаляются из `test`.*

```python
empty_cols = X_train.columns[X_train.isna().mean() > 0.6].tolist()
print("Столбцы с >60% пропусков:", empty_cols)

X_train = X_train.drop(columns=empty_cols)
X_test = X_test.drop(columns=empty_cols)
num_cols = [c for c in num_cols if c not in empty_cols]
cat_cols = [c for c in cat_cols if c not in empty_cols]
feature_cols = num_cols + cat_cols

# Если нужно удалить строки с пропусками (обязательно синхронно с y!):
# keep_tr = X_train.notna().all(axis=1)
# keep_te = X_test.notna().all(axis=1)
# X_train, y_train = X_train[keep_tr], y_train[keep_tr]
# X_test, y_test = X_test[keep_te], y_test[keep_te]
```

#### Вариант 5.2Б — Статистическая импутация (медиана / среднее + мода / константа)
*Медиана устойчива к выбросам, среднее подходит для симметричных распределений; для категорий — мода или отдельная категория `'Unknown'`.*

```python
X_train_imp = X_train.copy()
X_test_imp = X_test.copy()

for col in num_cols:
    val = X_train_imp[col].median()  # альтернатива для симметричных данных: .mean()
    X_train_imp[col] = X_train_imp[col].fillna(val)
    X_test_imp[col] = X_test_imp[col].fillna(val)

for col in cat_cols:
    modes = X_train_imp[col].mode(dropna=True)
    val = modes.iloc[0] if len(modes) else "Unknown"  # или сразу "Unknown" при MNAR
    X_train_imp[col] = X_train_imp[col].fillna(val)
    X_test_imp[col] = X_test_imp[col].fillna(val)

print("Осталось пропусков (train / test):", X_train_imp.isna().sum().sum(), X_test_imp.isna().sum().sum())
```

#### Вариант 5.2В — Добавление индикаторов пропуска (для MNAR)
*Создаёт бинарный флаг `<col>_was_missing` (1 — был пропуск, 0 — нет) до заполнения, сохраняя сигнал для модели.*

```python
cols_with_na = [c for c in feature_cols if X_train[c].isna().any()]
X_train_ind = X_train.copy()
X_test_ind = X_test.copy()

for col in cols_with_na:
    X_train_ind[f"{col}_is_missing"] = X_train[col].isna().astype(int)
    X_test_ind[f"{col}_is_missing"] = X_test[col].isna().astype(int)

print("Добавлено индикаторов пропуска:", len(cols_with_na))
```

#### Вариант 5.2Г — Машинные методы (KNNImputer с масштабированием и MICE)
*KNN требует предварительного скалирования (иначе признак с большим масштабом забьёт расстояния); MICE поочерёдно предсказывает пропуски регрессией по остальным признакам.*

```python
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. KNNImputer в паре со StandardScaler (строго fit на train)
knn_pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNNImputer(n_neighbors=5))])
X_train_knn = pd.DataFrame(knn_pipe.fit_transform(X_train[num_cols]), columns=num_cols)
X_test_knn = pd.DataFrame(knn_pipe.transform(X_test[num_cols]), columns=num_cols)

# 2. IterativeImputer (MICE) — сохраняет корреляции между признаками
mice_imp = IterativeImputer(random_state=SEED, max_iter=10)
X_train_mice = pd.DataFrame(mice_imp.fit_transform(X_train[num_cols]), columns=num_cols)
X_test_mice = pd.DataFrame(mice_imp.transform(X_test[num_cols]), columns=num_cols)
print("KNN / MICE выполнены без пропусков:", X_train_knn.isna().sum().sum(), X_train_mice.isna().sum().sum())
```

#### Вариант 5.2Д — Заполнение для временных рядов (`ffill` / `bfill` / интерполяция)
*Используйте только когда строки строго упорядочены во времени.*

```python
# Раскомментируйте для временных рядов (применяется отдельно внутри train и test!):
# X_train_ts = X_train[num_cols].interpolate(method="linear").ffill().bfill()
# X_test_ts = X_test[num_cols].interpolate(method="linear").ffill().bfill()
```

#### Блок 5.2Е — Сравнение статистических и машинных методов импутации
*Искусственно скрываем 10% известных чисел в `train`, восстанавливаем их четырьмя методами и сравниваем среднюю абсолютную ошибку (MAE) — меньше = лучше.*

```python
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler

sample = X_train[num_cols].sample(min(500, len(X_train)), random_state=SEED)
sample = sample.loc[:, sample.count() >= 5]

rng = np.random.default_rng(SEED)
mask = sample.notna() & (rng.random(sample.shape) < 0.1)
masked = sample.mask(mask)

# Масштабируем для KNN, затем возвращаем в исходные единицы для честного сравнения MAE
scaler_tmp = StandardScaler().fit(masked)
knn_restored = scaler_tmp.inverse_transform(
    KNNImputer(n_neighbors=5).fit_transform(scaler_tmp.transform(masked))
)

imputers = {
    "Mean": SimpleImputer(strategy="mean").fit_transform(masked),
    "Median": SimpleImputer(strategy="median").fit_transform(masked),
    "KNN_scaled": knn_restored,
    "MICE": IterativeImputer(random_state=SEED, max_iter=5).fit_transform(masked),
}

mae_df = pd.DataFrame({
    name: (sample - restored).abs().where(mask).mean()
    for name, restored in imputers.items()
})
display(mae_df.round(4))
print("Средняя ошибка (по всем столбцам):\n", mae_df.mean().round(4))
```

## 6. Детекция выбросов и многомерных аномалий

**Краткая теория:**
- **Выброс (Outlier)** — одномерный экстремум в одном столбце (например, возраст 250 лет).
- **Аномалия (Anomaly)** — многомерное отклонение: каждое значение по отдельности в норме, но их комбинация нетипична (возраст 12 лет + стаж вождения 10 лет).
- **Важно — всегда ли удалять?** Нет! Удаляют явные ошибки ввода/сбои датчиков. Реальные бизнес-события (VIP-чеки, фрод, пики) удалять нельзя — вместо этого используют **винзоризацию (`clip`)**, **логарифмирование** или **робастные модели** (`RobustScaler`, деревья).

| Метод | Тип | Когда выбирать |
|---|---|---|
| **Вариант 6.1А — IQR (`1.5 * IQR` / `3 * IQR`)** | Одномерный | Универсальный стандарт; не требует нормальности; удобно делать `clip` |
| **Вариант 6.1Б — Z-score (`|z| > 3`)** | Одномерный | Только для распределений, близких к нормальному |
| **Вариант 6.1В — Модифицированный Z-score (MAD)** | Одномерный | Робастный аналог Z-score — сам не искажается жёсткими выбросами |
| **Вариант 6.1Г — Квантильное отсечение (1%–99%)** | Одномерный | Простое обрезание хвостов на больших выборках |
| **Вариант 6.2А — IsolationForest + LOF + OneClassSVM + DBSCAN** | Многомерный | Пересечение ≥2 детекторов резко снижает ложные срабатывания |
| **Блок 6.2Б — Визуализация аномалий (PCA и t-SNE)** | 2D-проекция | Показывает, лежат ли найденные аномалии на периферии облака данных |

### 6.1 Одномерные выбросы (гистограммы с границами, boxplot, IQR, Z-score, MAD, квантили)

#### Вариант 6.1А — Правило 1.5 * IQR + гистограммы с пограничными линиями + boxplot + клиппинг
*Считаем границы `Q1 - 1.5*IQR` и `Q3 + 1.5*IQR` строго на `train`, рисуем границы прямо на гистограммах и показываем безопасную обрезку (`clip`).*

```python
q1 = X_train[num_cols].quantile(0.25)
q3 = X_train[num_cols].quantile(0.75)
iqr = q3 - q1
low_iqr, high_iqr = q1 - 1.5 * iqr, q3 + 1.5 * iqr  # для экстремальных выбросов: 3.0 * iqr

out_mask_iqr = (X_train[num_cols] < low_iqr) | (X_train[num_cols] > high_iqr)
display(pd.DataFrame({
    "low_1.5IQR": low_iqr,
    "high_1.5IQR": high_iqr,
    "outliers_cnt": out_mask_iqr.sum(),
    "outliers_%": (out_mask_iqr.mean() * 100).round(2),
}).round(3))

# Гистограммы первых 4 числовых признаков с красными линиями границ выбросов
plot_nums = num_cols[:4]
fig, axes = plt.subplots(1, len(plot_nums), figsize=(4 * len(plot_nums), 3.2))
axes = [axes] if len(plot_nums) == 1 else axes
for col, ax in zip(plot_nums, axes):
    s = X_train[col].dropna()
    ax.hist(s, bins=20, edgecolor="black", alpha=0.7)
    ax.axvline(low_iqr[col], color="red", linestyle="--", label="IQR границы")
    ax.axvline(high_iqr[col], color="red", linestyle="--")
    ax.axvline(s.median(), color="green", linestyle=":", label="Медиана")
    ax.set_title(f"{col} (выбр.: {out_mask_iqr[col].sum()})")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

# Ящики с усами (boxplot)
X_train[num_cols[:8]].plot.box(figsize=(10, 3.2), rot=30, title="Ящики с усами (train)")
plt.tight_layout()
plt.show()

# Винзоризация (мягкое ограничение краёв строго по границам train, без потери строк):
X_train_clipped = X_train.copy()
X_test_clipped = X_test.copy()
X_train_clipped[num_cols] = X_train[num_cols].clip(lower=low_iqr, upper=high_iqr, axis=1)
X_test_clipped[num_cols] = X_test[num_cols].clip(lower=low_iqr, upper=high_iqr, axis=1)
```

#### Вариант 6.1Б и 6.1В — Правило трёх сигм (`Z-score`) и робастный `MAD`
*Классический Z-score (`|z| > 3`) чувствителен к сильным выбросам; модифицированный Z-score через MAD (`|M| > 3.5`) к ним устойчив.*

```python
# 1. Классический Z-score (|z| > 3)
means = X_train[num_cols].mean()
stds = X_train[num_cols].std().replace(0, 1)
z_flags = ((X_train[num_cols] - means) / stds).abs() > 3

# 2. Модифицированный Z-score через MAD (|M| > 3.5)
medians = X_train[num_cols].median()
mad = (X_train[num_cols] - medians).abs().median().replace(0, np.nan)
mad_flags = (0.6745 * (X_train[num_cols] - medians).abs() / mad).gt(3.5).fillna(False)

display(pd.DataFrame({
    "IQR_1.5": out_mask_iqr.sum(),
    "Z_gt_3": z_flags.sum(),
    "MAD_gt_3.5": mad_flags.sum(),
}))
```

#### Вариант 6.1Г — Квантильное отсечение (1%–99%)
*Простая альтернатива IQR для скошенных распределений.*

```python
low_q = X_train[num_cols].quantile(0.01)
high_q = X_train[num_cols].quantile(0.99)
q_flags = (X_train[num_cols] < low_q) | (X_train[num_cols] > high_q)
print("Строк за пределами [1%, 99%]:", q_flags.any(axis=1).sum())
```

### 6.2 Многомерные аномалии (ансамбль детекторов + визуализация в 2D)

#### Вариант 6.2А — IsolationForest, LOF, One-Class SVM и пересечение решений
*Перед LOF и One-Class SVM обязательно масштабируем числовые признаки (`RobustScaler`). Объект считаем уверенной аномалией, если его отметили ≥2 алгоритма.*

```python
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

num_filled = X_train[num_cols].fillna(X_train[num_cols].median())
num_scaled = RobustScaler().fit_transform(num_filled)

iso_anom = IsolationForest(contamination=0.05, random_state=SEED).fit_predict(num_scaled) == -1
lof_anom = LocalOutlierFactor(n_neighbors=min(20, len(num_scaled) - 1), contamination=0.05).fit_predict(num_scaled) == -1
svm_anom = OneClassSVM(nu=0.05, kernel="rbf").fit_predict(num_scaled) == -1
dbscan_anom = DBSCAN(eps=2.5, min_samples=5).fit_predict(num_scaled) == -1

anom_df = pd.DataFrame({
    "IsolationForest": iso_anom,
    "LOF": lof_anom,
    "OneClassSVM": svm_anom,
    "DBSCAN_noise": dbscan_anom,
}, index=X_train.index)

# Консенсус: объект отмечен минимум двумя разными алгоритмами
consensus_anom = anom_df[["IsolationForest", "LOF", "OneClassSVM"]].sum(axis=1) >= 2
print("Найдено каждым методом:\n", anom_df.sum())
print("\nПересечение (>=2 алгоритмов из IF/LOF/SVM):", consensus_anom.sum())
```

#### Блок 6.2Б — Визуализация аномалий в 2D через PCA и t-SNE
*Сжимаем пространство признаков до 2 осей (`PCA` сохраняет глобальную структуру, `t-SNE` — локальные кластеры) и подсвечиваем найденные аномалии красным.*

```python
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

pca_2d = PCA(n_components=2, random_state=SEED).fit_transform(num_scaled)
perp = min(30, max(5, len(num_scaled) // 5))
tsne_2d = TSNE(n_components=2, perplexity=perp, random_state=SEED).fit_transform(num_scaled)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, coords, title in [(axes[0], pca_2d, "PCA (2D)"), (axes[1], tsne_2d, "t-SNE (2D)")]:
    ax.scatter(coords[~consensus_anom, 0], coords[~consensus_anom, 1], alpha=0.5, s=20, label="Норма")
    ax.scatter(coords[consensus_anom, 0], coords[consensus_anom, 1], color="red", s=40, label="Аномалия (>=2)")
    ax.set_title(title)
    ax.legend()

plt.tight_layout()
plt.show()

# Если принято обоснованное решение удалить консенсусные аномалии из train (НЕ из test!):
# X_train = X_train[~consensus_anom].reset_index(drop=True)
# y_train = y_train[~consensus_anom].reset_index(drop=True)
```

## 7. Кодирование категорий, генерация признаков и масштабирование

**Краткая теория:**
- **Кодирование категорий:**
  - *Бинарные* → `0`/`1` через словарь `map`.
  - *Порядковые* (low < medium < high) → `OrdinalEncoder` с явным порядком.
  - *Номинальные (≤10–15 уровней)* → `OneHotEncoder(handle_unknown="ignore")` (для линейных моделей можно `drop="first"`, чтобы убрать дамми-ловушку).
  - *Высокая кардинальность (>15 уровней)* → `Frequency Encoding` или `TargetEncoder` (обязательно с кросс-фиттингом внутри `train`, иначе — утечка таргета!).
- **Генерация признаков (Feature Engineering):** доменные формулы, отношения/произведения, логарифм/Йео–Джонсон от асимметрии, `groupby`-агрегации, биннинг и календарные/лаговые признаки для дат.
- **Скалирование (диспропорция масштабов):** критично для **KNN, SVM, PCA, нейросетей и линейных моделей с регуляризацией (Ridge/Lasso/LogReg)**; **НЕ требуется** для деревьев, Random Forest и бустинга.

### 7.1 Варианты кодирования категориальных признаков

#### Вариант 7.1А — Бинарное и порядковое кодирование (`map` / `OrdinalEncoder`)
*Сохраняет естественный порядок категорий и не раздувает число столбцов.*

```python
from sklearn.preprocessing import OrdinalEncoder

# 1. Бинарный признак через явный словарь:
# binary_map = {"+": 1, "-": 0}  # или {"yes": 1, "no": 0}
# X_train["bin_col"] = X_train["bin_col"].map(binary_map)
# X_test["bin_col"] = X_test["bin_col"].map(binary_map)

# 2. Порядковый признак с явным порядком уровней:
# ord_enc = OrdinalEncoder(categories=[["low", "medium", "high"]], handle_unknown="use_encoded_value", unknown_value=-1)
# X_train[["ord_col"]] = ord_enc.fit_transform(X_train[["ord_col"]])
# X_test[["ord_col"]] = ord_enc.transform(X_test[["ord_col"]])
```

#### Вариант 7.1Б — Frequency Encoding (для высокой кардинальности)
*Заменяет категорию на её долю в `train`; неизвестные категории на `test` получают `0`.*

```python
if cat_cols:
    col_freq = cat_cols[0]
    freqs = X_train[col_freq].value_counts(normalize=True)
    tr_freq = X_train[col_freq].map(freqs).fillna(0)
    te_freq = X_test[col_freq].map(freqs).fillna(0)
    print(f"Пример Frequency Encoding для {col_freq}:", tr_freq.head(3).round(3).tolist())
```

#### Вариант 7.1В — Target Encoding (с защитой от утечки таргета)
*Встроенный `sklearn.preprocessing.TargetEncoder` использует внутренний out-of-fold кросс-фиттинг и сглаживание, предотвращая Target Leakage.*

```python
from sklearn.preprocessing import TargetEncoder

if cat_cols:
    te = TargetEncoder(target_type="multiclass", smooth="auto", random_state=SEED)
    X_train_te = te.fit_transform(X_train[cat_cols].fillna("missing"), y_train)
    X_test_te = te.transform(X_test[cat_cols].fillna("missing"))
    print("Размер после TargetEncoder:", X_train_te.shape, X_test_te.shape)
```

#### Вариант 7.1Г — Кодирование текстовой цели `y` через `LabelEncoder`
*Обязательно для `XGBoost` / `LightGBM` при строковых классах; метод `inverse_transform` возвращает исходные названия.*

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
print("Соответствие классов:", dict(enumerate(le.classes_)))
```

### 7.2 Генерация новых признаков (Feature Engineering)

| Что хотим поймать | Какой вариант брать |
|---|---|
| Нелинейные взаимодействия и отношения чисел | **Вариант 7.2А** |
| Сильная асимметрия (`skew > 1`) в числовых признаках | **Вариант 7.2Б (`log1p` / Yeo-Johnson)** |
| Отклонение объекта от среднего по его группе/категории | **Вариант 7.2В (`groupby`-агрегации по `train`)** |
| Разбиение числа на интервалы (биннинг для линейных моделей) | **Вариант 7.2Г** |
| Признаки из даты/времени (`dt`, `sin`/`cos`, лаги и скользящие окна) | **Вариант 7.2Д** |

#### Вариант 7.2А — Математические взаимодействия и отношения
*Простые отношения и произведения часто дают заметный прирост качества (всегда считаем одинаково для `train` и `test`).*

```python
if len(num_cols) >= 2:
    c1, c2 = num_cols[0], num_cols[1]
    X_tr_fe = X_train.copy()
    X_te_fe = X_test.copy()

    # Отношение (защита от деления на 0) и произведение
    X_tr_fe["ratio_1_2"] = X_tr_fe[c1] / (X_tr_fe[c2].abs() + 1e-5)
    X_te_fe["ratio_1_2"] = X_te_fe[c1] / (X_te_fe[c2].abs() + 1e-5)
    X_tr_fe["prod_1_2"] = X_tr_fe[c1] * X_tr_fe[c2]
    X_te_fe["prod_1_2"] = X_te_fe[c1] * X_te_fe[c2]
    print("Пример новых фич:", ["ratio_1_2", "prod_1_2"])
```

#### Вариант 7.2Б — Устранение асимметрии (`log1p` и преобразование Йео–Джонсона)
*`log1p` работает только для `x >= 0`, а `PowerTransformer(method='yeo-johnson')` подходит для любых чисел, включая отрицательные и нули.*

```python
from sklearn.preprocessing import PowerTransformer

# Находим сильно скошенные числовые признаки на train
skewed = [c for c in num_cols if abs(X_train[c].skew()) > 1.0]
print("Сильно скошенные признаки (|skew| > 1):", skewed)

if num_cols:
    pt = PowerTransformer(method="yeo-johnson", standardize=False)
    tr_yj = pt.fit_transform(X_train[num_cols].fillna(X_train[num_cols].median()))
    te_yj = pt.transform(X_test[num_cols].fillna(X_train[num_cols].median()))
    print("Yeo-Johnson применён к", tr_yj.shape[1], "признакам")
```

#### Вариант 7.2В — Агрегации по категориям (`groupby` строго по `train`)
*Вычисляем среднее числового признака внутри каждой категории по `train` и переносим на `test` через `map`, чтобы не было утечки.*

```python
if cat_cols and num_cols:
    g_col, v_col = cat_cols[0], num_cols[0]
    group_means = X_train.groupby(g_col)[v_col].mean()
    global_mean = X_train[v_col].mean()

    tr_dev = X_train[v_col] - X_train[g_col].map(group_means).fillna(global_mean)
    te_dev = X_test[v_col] - X_test[g_col].map(group_means).fillna(global_mean)
    print(f"Отклонение {v_col} от среднего по {g_col} — готово (NaN train: {tr_dev.isna().sum()})")
```

#### Вариант 7.2Г — Дискретизация (биннинг) числового признака
*Разбивает непрерывное число на квантильные интервалы по границам `train`.*

```python
from sklearn.preprocessing import KBinsDiscretizer

if num_cols:
    binner = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
    tr_bins = binner.fit_transform(X_train[[num_cols[0]]].fillna(X_train[num_cols[0]].median()))
    te_bins = binner.transform(X_test[[num_cols[0]]].fillna(X_train[num_cols[0]].median()))
    print("Уникальных бинов на train:", np.unique(tr_bins))
```

#### Вариант 7.2Д — Признаки из даты/времени, циклическое `sin`/`cos` и лаги
*Циклическое кодирование сохраняет близость 23:00 к 00:00 (и декабря к январю); лаги и скользящие окна используются для временных рядов.*

```python
# Раскомментируйте, если в данных есть колонка с датой/временем:
# dt = pd.to_datetime(df[TIME_COL])
# df["month"] = dt.dt.month
# df["dayofweek"] = dt.dt.dayofweek
# df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
# df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
# df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
#
# Для временных рядов (строго после сортировки по времени):
# df["lag_1"] = df[TARGET_COL].shift(1)
# df["roll_mean_7"] = df[TARGET_COL].shift(1).rolling(7).mean()
```

### 7.3 Масштабирование и итоговый `ColumnTransformer`

| Скейлер | Формула / диапазон | Когда выбирать |
|---|---|---|
| `StandardScaler()` | `(x - mean) / std` (среднее 0, std 1) | Универсальный стандарт без жёстких выбросов |
| `RobustScaler()` | `(x - median) / IQR` | Лучший выбор, если выбросы решено оставить |
| `MinMaxScaler()` | `(x - min) / (max - min)` → `[0, 1]` | Нужны строгие границы, выбросов нет |
| `MaxAbsScaler()` | `x / max(|x|)` → `[-1, 1]` | Для разреженных матриц (не сдвигает нули) |

*Собираем чистый `preprocessor` на базе `ColumnTransformer` — он исключает утечку данных и напрямую вставляется в `Pipeline` с любой моделью.*

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler

# Подставьте нужный скейлер: StandardScaler() | RobustScaler() | MinMaxScaler() | MaxAbsScaler()
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Для линейных моделей можно добавить drop="first", если нужна защита от дамми-ловушки
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
    ],
    verbose_feature_names_out=True,
)

# Обучаем строго на train, трансформируем train и test
X_train_prep = preprocessor.fit_transform(X_train)
X_test_prep = preprocessor.transform(X_test)
prep_cols = preprocessor.get_feature_names_out()

train_prep_df = pd.DataFrame(X_train_prep, columns=prep_cols, index=train_df.index)
test_prep_df = pd.DataFrame(X_test_prep, columns=prep_cols, index=test_df.index)
print("До предобработки:", X_train.shape, "-> После:", train_prep_df.shape)
```

### 7.4 Сохранение подготовленных таблиц и упаковка в `.zip`
*Экспортируем очищенные `train_processed.csv` и `test_processed.csv` (вместе с ключами и целью) и архивируем их.*

```python
train_out = pd.concat([train_df[service_cols], train_prep_df, train_df[[TARGET_COL]]], axis=1)
test_out = pd.concat([test_df[service_cols], test_prep_df, test_df[[TARGET_COL]]], axis=1)

train_out.to_csv("train_processed.csv", index=False)
test_out.to_csv("test_processed.csv", index=False)

with ZipFile("processed_data.zip", "w", ZIP_DEFLATED) as zf:
    zf.write("train_processed.csv")
    zf.write("test_processed.csv")
    for info in zf.infolist():
        print(f"В архиве: {info.filename} ({info.file_size} байт)")
```

## 8. Анализ зависимостей и отбор признаков

**Краткая теория:** анализ зависимостей строго на `train` решает две задачи — находит дублирующие
признаки (мультиколлинеарность) и подсказывает, какие модели лучше подойдут (при сильных линейных
связях хороши линейные модели, при высоком MI и низком Пирсоне — деревья и бустинг).

| Связь | Метод | Что проверяет и когда выбирать |
|---|---|---|
| Вход ↔ Вход | **Пирсон** | Линейная связь числовых признаков |
| Вход ↔ Вход | **Спирмен / Кендалл** | Монотонная ранговая связь, устойчива к выбросам и нелинейности |
| Вход ↔ Вход | **VIF** | Мультиколлинеарность (`VIF > 5–10` мешает линейным моделям) |
| Вход ↔ Цель | **ANOVA (`f_classif`)** | Проверяет различие средних значений признака между классами |
| Вход ↔ Цель | **Краскел–Уоллис** | Непараметрический аналог ANOVA, не требует нормальности |
| Вход ↔ Цель | **Взаимная информация (MI)** | Улавливает любые зависимости, включая нелинейные |
| Вход ↔ Цель | **Random Forest Importance** | Вклад признака в разбиения деревьев с учётом взаимодействий |

*Берём подготовленную обучающую матрицу без константных столбцов (или загружаем готовый `train_processed.csv`, если анализ идёт отдельно).*

```python
# Если стартуете с готового CSV на диске — раскомментируйте:
# ready_df = pd.read_csv("train_processed.csv")
# X_analysis = ready_df.drop(columns=[TARGET_COL] + [c for c in service_cols if c in ready_df])
# y_analysis = ready_df[TARGET_COL]

X_analysis = train_prep_df.loc[:, train_prep_df.nunique() > 1].copy()
y_analysis = y_train.copy()
print("Признаков для анализа:", X_analysis.shape[1])
```

### 8.1 Связи между входными признаками (Пирсон, Спирмен, Кендалл, VIF)

#### Вариант 8.1А — Корреляция Пирсона (линейная) + heatmap + топ-10 пар
*Показывает сильнейшие линейные пары; значения `|r| > 0.85` сигнализируют об избыточности.*

```python
corr_p = X_analysis.corr(method="pearson")
upper = np.triu(np.ones(corr_p.shape, dtype=bool), k=1)
top_p = corr_p.where(upper).stack()
display(top_p.loc[top_p.abs().nlargest(10).index].rename("Pearson").round(3))

plt.figure(figsize=(9, 6))
sns.heatmap(corr_p.iloc[:15, :15], cmap="vlag", center=0, vmin=-1, vmax=1)
plt.title("Корреляция Пирсона (первые 15 признаков)")
plt.tight_layout()
plt.show()
```

#### Вариант 8.1Б — Корреляция Спирмена (ранговая, устойчива к выбросам)
*Если Спирмен заметно выше Пирсона, связь монотонна, но нелинейна.*

```python
corr_s = X_analysis.corr(method="spearman")
upper = np.triu(np.ones(corr_s.shape, dtype=bool), k=1)
top_s = corr_s.where(upper).stack()
display(top_s.loc[top_s.abs().nlargest(10).index].rename("Spearman").round(3))

plt.figure(figsize=(9, 6))
sns.heatmap(corr_s.iloc[:15, :15], cmap="vlag", center=0, vmin=-1, vmax=1)
plt.title("Корреляция Спирмена (первые 15 признаков)")
plt.tight_layout()
plt.show()
```

#### Вариант 8.1В — Корреляция Кендалла
*Хороша на малых выборках и при большом количестве совпадающих значений.*

```python
corr_k = X_analysis.iloc[:, :15].corr(method="kendall")
upper = np.triu(np.ones(corr_k.shape, dtype=bool), k=1)
top_k = corr_k.where(upper).stack()
display(top_k.loc[top_k.abs().nlargest(10).index].rename("Kendall").round(3))
```

#### Вариант 8.1Г — Оценка мультиколлинеарности (VIF)
*Считает `VIF = 1 / (1 - R²)` для каждого числового признака: `VIF = 1` — связи нет, `VIF > 5–10` — сильная избыточность.*

```python
from sklearn.linear_model import LinearRegression

num_an = X_analysis.filter(like="num__") if any(c.startswith("num__") for c in X_analysis) else X_analysis

vif_map = {}
for col in num_an.columns:
    others = num_an.drop(columns=col)
    if others.shape[1] == 0:
        vif_map[col] = 1.0
        continue
    r2 = LinearRegression().fit(others, num_an[col]).score(others, num_an[col])
    vif_map[col] = np.inf if r2 >= 1 - 1e-10 else 1.0 / (1.0 - r2)

display(pd.Series(vif_map, name="VIF").sort_values(ascending=False).round(2))
```

### 8.2 Связи входных признаков с целью и отбор признаков
*Совмещаем 4 независимых метода оценки влияния признаков на цель и строим сводный рейтинг.*

```python
from scipy.stats import kruskal
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif

# 1. ANOVA F-статистика
f_stat, _ = f_classif(X_analysis, y_analysis)

# 2. Критерий Краскела-Уоллиса
groups = [part for _, part in X_analysis.groupby(y_analysis, observed=True)]
kruskal_stat = [kruskal(*(g[col] for g in groups)).statistic for col in X_analysis.columns]

# 3. Взаимная информация (нелинейные связи)
is_discrete = X_analysis.columns.str.startswith("cat__")
mi_scores = mutual_info_classif(
    X_analysis, y_analysis, discrete_features=is_discrete, random_state=SEED
)

# 4. Важность признаков через случайный лес
rf_eval = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
rf_eval.fit(X_analysis, y_analysis)

target_scores = pd.DataFrame({
    "ANOVA_F": f_stat,
    "Kruskal_H": kruskal_stat,
    "Mutual_Info": mi_scores,
    "RF_Importance": rf_eval.feature_importances_,
}, index=X_analysis.columns)

target_scores["Mean_Rank"] = target_scores.rank(pct=True).mean(axis=1)
target_scores = target_scores.sort_values("Mean_Rank", ascending=False)
display(target_scores.head(12).round(4))
```

*Визуализируем топ-10 признаков по каждому критерию и график связи сильнейшего признака с целью.*

```python
methods_to_plot = ["ANOVA_F", "Kruskal_H", "Mutual_Info", "RF_Importance"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for col, ax in zip(methods_to_plot, axes.flat):
    target_scores[col].nlargest(10).sort_values().plot.barh(ax=ax, title=col)
plt.tight_layout()
plt.show()

# Проверка распределения сильнейшего признака по классам
top_feat = target_scores.index[0]
plt.figure(figsize=(8, 4))
sns.boxplot(x=y_analysis, y=X_analysis[top_feat])
plt.title(f"Распределение {top_feat} по классам")
plt.xticks(rotation=25)
plt.tight_layout()
plt.show()
```

#### Опционально — Автоматический отбор признаков (`SelectKBest` и `RFE`)
*Полезно, если признаков слишком много и хочется проверить качество на компактном подмножестве.*

```python
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression

k_top = min(10, X_analysis.shape[1])
# Filter-метод: отбор k лучших по ANOVA F
kbest = SelectKBest(score_func=f_classif, k=k_top).fit(X_analysis, y_analysis)
print("Top-K (SelectKBest):", X_analysis.columns[kbest.get_support()].tolist())

# Wrapper-метод: рекурсивное исключение признаков (RFE)
rfe = RFE(LogisticRegression(max_iter=1000), n_features_to_select=k_top).fit(X_analysis, y_analysis)
print("Top-K (RFE):", X_analysis.columns[rfe.get_support()].tolist())
```

## 9. Baseline, кросс-валидация, пул моделей и настройка гиперпараметров

**Краткая теория:**
- **Baseline (`DummyClassifier`)** — точка отсчёта. Если сложная модель едва превосходит `Dummy`, в данных нет сигнала или в пайплайне ошибка.
- **Пул моделей (Bias vs Variance):**
  - *Линейные (`LogisticRegression`)* — быстрые, интерпретируемые, строят линейную границу.
  - *Метрические (`KNN`, `SVC` с RBF)* — ловят локальные и нелинейные границы, требуют скалирования.
  - *Бэггинг (`RandomForest`, `ExtraTrees`)* — усредняют глубокие деревья, **снижают дисперсию (Variance)**.
  - *Бустинг (`HistGradientBoosting`, `CatBoost`, `XGBoost`, `LightGBM`)* — последовательно исправляют ошибки, **снижают смещение (Bias)**; обычно лидеры на таблицах.
- **Кросс-валидация + `Pipeline`:** предобработка обязана стоять внутри `Pipeline`, чтобы на каждом фолде CV обучаться строго на тренировочной части.
- **Поиск гиперпараметров:** `GridSearchCV` (полный перебор) → `RandomizedSearchCV` (быстрый случайный) → **`Optuna` (байесовский алгоритм TPE)**.

### 9.1 Выбор схемы кросс-валидации (выполните 1 нужную ячейку)
| Ситуация | Схема CV |
|---|---|
| Обычная классификация | **Вариант 9.1А — `StratifiedKFold`** |
| Есть группы `GROUP_COL` | **Вариант 9.1Б — `GroupKFold`** |
| Есть группы `GROUP_COL` и важен баланс классов | **Вариант 9.1В — `StratifiedGroupKFold`** |
| Временные ряды | **Вариант 9.1Г — `TimeSeriesSplit`** |

```python
# Вариант 9.1А — StratifiedKFold (стандарт для классификации)
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_splits = list(cv.split(X_train, y_train))
```

```python
# Вариант 9.1Б — GroupKFold (если есть GROUP_COL)
from sklearn.model_selection import GroupKFold

cv = GroupKFold(n_splits=5)
cv_splits = list(cv.split(X_train, y_train, groups=train_df[GROUP_COL]))
```

```python
# Вариант 9.1В — StratifiedGroupKFold (группы + сохранение долей классов)
from sklearn.model_selection import StratifiedGroupKFold

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_splits = list(cv.split(X_train, y_train, groups=train_df[GROUP_COL]))
```

```python
# Вариант 9.1Г — TimeSeriesSplit (для временных рядов)
from sklearn.model_selection import TimeSeriesSplit

cv = TimeSeriesSplit(n_splits=5)
cv_splits = list(cv.split(X_train))
```

### 9.2 Baseline-модель (`DummyClassifier`)
*Фиксируем базовый ориентир на кросс-валидации для стратегий `most_frequent` (самый частый класс) и `stratified` (случайно по долям классов).*

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score

SCORING = "f1_macro"  # альтернативы: "f1_weighted", "balanced_accuracy", "roc_auc" (бинарная)

for strat in ["most_frequent", "stratified"]:
    dummy = DummyClassifier(strategy=strat, random_state=SEED)
    sc = cross_val_score(dummy, X_train, y_train, cv=cv_splits, scoring=SCORING)
    print(f"Dummy ({strat:13s}) | CV {SCORING}: {sc.mean():.4f} ± {sc.std():.4f}")
```

### 9.3 Обучение пула моделей и подбор гиперпараметров

#### Вариант 9.3А — Полный перебор (`GridSearchCV`) для всего пула моделей
*Каждая модель обёрнута в `Pipeline`, лучшая выбирается строго по метрике кросс-валидации.*

```python
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

models_grid = {
    "Dummy": (DummyClassifier(strategy="most_frequent"), {}),
    "LogReg": (LogisticRegression(max_iter=1000), {"C": [0.1, 1.0, 10.0]}),
    "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 9]}),
    "SVC_RBF": (SVC(probability=True, random_state=SEED), {"C": [0.5, 2.0]}),
    "Tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [4, 8, None]}),
    "RandomForest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [8, None]},
    ),
    "ExtraTrees": (
        ExtraTreesClassifier(random_state=SEED, n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [8, None]},
    ),
    "HistGB": (
        HistGradientBoostingClassifier(random_state=SEED),
        {"max_leaf_nodes": [15, 31], "learning_rate": [0.05, 0.1]},
    ),
}

fitted_searches = {}
cv_rows = []

for name, (estimator, params) in models_grid.items():
    pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
    grid = {f"model__{k}": v for k, v in params.items()}

    search = GridSearchCV(pipe, grid, cv=cv_splits, scoring=SCORING, n_jobs=-1)
    search.fit(X_train, y_train)

    fitted_searches[name] = search
    cv_rows.append({
        "Модель": name,
        f"CV_{SCORING}": search.best_score_,
        "CV_std": search.cv_results_["std_test_score"][search.best_index_],
        "Лучшие параметры": search.best_params_,
    })

cv_table = pd.DataFrame(cv_rows).sort_values(f"CV_{SCORING}", ascending=False)
display(cv_table)

best_name = cv_table.iloc[0]["Модель"]
best_model = fitted_searches[best_name].best_estimator_
print("Лучшая модель по CV:", best_name)
```

#### Вариант 9.3Б — Случайный поиск (`RandomizedSearchCV`)
*Быстрее перебирает широкие пространства гиперпараметров.*

```python
from sklearn.model_selection import RandomizedSearchCV

rf_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
])
param_dist = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [5, 10, 15, None],
    "model__min_samples_leaf": [1, 2, 4, 8],
}

rand_search = RandomizedSearchCV(
    rf_pipe, param_dist, n_iter=10, cv=cv_splits, scoring=SCORING, random_state=SEED, n_jobs=-1
)
rand_search.fit(X_train, y_train)
print("Лучший CV score:", round(rand_search.best_score_, 4), "| Параметры:", rand_search.best_params_)
```

#### Вариант 9.3В (опционально) — Байесовская оптимизация с `Optuna` (TPE)
*Подбирает гиперпараметры интеллектуально, фокусируясь на перспективных областях пространства, затем обучает победителя на всём `train`.*

```python
# Требуется: pip install optuna
import optuna
from sklearn.model_selection import cross_val_score

optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 50, 300, step=50),
            max_depth=trial.suggest_int("max_depth", 3, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 8),
            random_state=SEED,
            n_jobs=-1,
        )),
    ])
    return cross_val_score(pipe, X_train, y_train, cv=cv_splits, scoring=SCORING, n_jobs=-1).mean()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=20)
print("Optuna best CV:", round(study.best_value, 4), "| Параметры:", study.best_params)

# Обучаем найденную лучшую модель на всей обучающей выборке
optuna_best = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(**study.best_params, random_state=SEED, n_jobs=-1)),
]).fit(X_train, y_train)
```

#### Вариант 9.3Г (опционально) — Градиентный бустинг (`CatBoost`, `XGBoost`, `LightGBM`)
*Сравнение трёх популярных библиотек бустинга на тех же фолдах CV.*

```python
# Требуются: pip install catboost xgboost lightgbm
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

y_tr_num = LabelEncoder().fit_transform(y_train)
boosters = {
    "CatBoost": CatBoostClassifier(iterations=150, verbose=False, random_seed=SEED),
    "XGBoost": XGBClassifier(n_estimators=150, random_state=SEED, eval_metric="logloss"),
    "LightGBM": LGBMClassifier(n_estimators=150, verbosity=-1, random_state=SEED),
}

for name, clf in boosters.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    scores = cross_val_score(pipe, X_train, y_tr_num, cv=cv_splits, scoring=SCORING)
    print(f"{name:10s} | CV {SCORING}: {scores.mean():.4f} ± {scores.std():.4f}")
```

## 10. Оценка на тесте, контроль переобучения, дисбаланс и SHAP

**Краткая теория (метрики, переобучение и SHAP):**
- **Accuracy** — доля верных ответов (опасна при дисбалансе: 99% класса 0 дадут 0.99 на константе!).
- **Precision** — точность (важна, когда дорог ложный сигнал: спам-фильтр); **Recall** — полнота (важна, когда опасно пропустить событие: медицина, фрод).
- **F1-score** — баланс Precision и Recall (`macro` — равный вес классов, `weighted` — по размеру классов).
- **ROC-AUC** — качество ранжирования по всем порогам (`0.5` — угадывание, `1.0` — идеал); при жёстком дисбалансе (1:100+) надёжнее **PR-AUC**.
- **Log-Loss** — качество калибровки вероятностей (жёстко штрафует за уверенные ошибки).
- **Контроль переобучения:** большой разрыв `Train >> Test` = **переобучение (High Variance)**; оба результата низкие = **недообучение (High Bias)**.
- **SHAP Beeswarm plot:** ось Y — признаки по важности сверху вниз; ось X — вклад в прогноз (`>0` повышает, `<0` снижает); цвет — значение признака (красный = высокое, синий = низкое).

### 10.1 Сводная оценка всех моделей на тесте и контроль переобучения (Train vs CV vs Test)
*Считаем ключевые метрики на отложенном `test`, сравниваем победителя с `Dummy` и проверяем разрыв между `train` и `test`.*

```python
from sklearn import metrics
from sklearn.utils.class_weight import compute_sample_weight

sample_weights = compute_sample_weight(class_weight="balanced", y=y_test)
test_rows = []

for name, search in fitted_searches.items():
    y_pred = search.predict(X_test)
    row = {
        "Модель": name,
        "Accuracy": metrics.accuracy_score(y_test, y_pred),
        "Weighted_Acc": metrics.accuracy_score(y_test, y_pred, sample_weight=sample_weights),
        "Balanced_Acc": metrics.balanced_accuracy_score(y_test, y_pred),
        "F1_weighted": metrics.f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1_macro": metrics.f1_score(y_test, y_pred, average="macro", zero_division=0),
    }
    if hasattr(search, "predict_proba"):
        row["LogLoss"] = metrics.log_loss(y_test, search.predict_proba(X_test), labels=search.classes_)
    test_rows.append(row)

test_table = pd.DataFrame(test_rows).set_index("Модель").sort_values("F1_macro", ascending=False)
display(test_table.round(4))

# Контроль переобучения: сравнение Train, CV и Test для лучшей модели и Dummy
y_pred_tr = best_model.predict(X_train)
y_pred_te = best_model.predict(X_test)
f1_tr = metrics.f1_score(y_train, y_pred_tr, average="macro", zero_division=0)
f1_cv = fitted_searches[best_name].best_score_
f1_te = metrics.f1_score(y_test, y_pred_te, average="macro", zero_division=0)
f1_dummy = test_table.loc["Dummy", "F1_macro"]

print(f"Контроль переобучения ({best_name}):")
print(f"  Train F1_macro: {f1_tr:.4f} | CV: {f1_cv:.4f} | Test: {f1_te:.4f} | Разрыв (Train-Test): {f1_tr - f1_te:+.4f}")
print(f"  Прирост к Dummy на Test: {f1_te - f1_dummy:+.4f}")

print(f"\nОтчёт по классам ({best_name}):")
print(metrics.classification_report(y_test, y_pred_te, zero_division=0))

metrics.ConfusionMatrixDisplay.from_predictions(y_test, y_pred_te, xticks_rotation=30)
plt.title(f"Матрица ошибок — {best_name}")
plt.tight_layout()
plt.show()
```

### 10.2 ROC-AUC и PR-AUC кривые
| Ситуация | Вариант |
|---|---|
| Ровно 2 класса (бинарная: ROC-AUC + PR-AUC) | **Вариант 10.2А** |
| 3 и более классов (многоклассовая OvR + micro/macro) | **Вариант 10.2Б** |

#### Вариант 10.2А — Бинарная ROC-AUC и PR-AUC кривые
*Строит обе кривые рядом — PR-AUC особенно информативна при редком положительном классе.*

```python
proba_pos = best_model.predict_proba(X_test)[:, 1]
pos_label = best_model.classes_[1]
y_true_bin = (y_test == pos_label).astype(int)

fpr, tpr, _ = metrics.roc_curve(y_true_bin, proba_pos)
prec, rec, _ = metrics.precision_recall_curve(y_true_bin, proba_pos)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].plot(fpr, tpr, label=f"AUC = {metrics.auc(fpr, tpr):.3f}")
axes[0].plot([0, 1], [0, 1], "k--")
axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"ROC-кривая ({best_name})")
axes[0].legend()

axes[1].plot(rec, prec, label=f"PR-AUC = {metrics.average_precision_score(y_true_bin, proba_pos):.3f}")
axes[1].set(xlabel="Recall", ylabel="Precision", title=f"PR-кривая ({best_name})")
axes[1].legend()

plt.tight_layout()
plt.show()
```

#### Вариант 10.2Б — Многоклассовые ROC-AUC кривые (One-vs-Rest + micro и macro)
*Рисует отдельную ROC-кривую для каждого класса и два усреднения: `micro` (вклад каждого объекта) и `macro` (равный вес классов).*

```python
proba = best_model.predict_proba(X_test)
classes = best_model.classes_
y_bin = (y_test.to_numpy()[:, None] == classes).astype(int)

fpr_grid = np.linspace(0, 1, 500)
interp_tprs, class_aucs = [], []

plt.figure(figsize=(7.5, 5.5))
for i, cls in enumerate(classes):
    if y_bin[:, i].sum() == 0 or y_bin[:, i].sum() == len(y_bin):
        continue
    fpr, tpr, _ = metrics.roc_curve(y_bin[:, i], proba[:, i])
    cls_auc = metrics.auc(fpr, tpr)
    class_aucs.append(cls_auc)
    interp_tprs.append(np.interp(fpr_grid, fpr, tpr))
    plt.plot(fpr, tpr, label=f"{cls} (AUC = {cls_auc:.3f})")

fpr_micro, tpr_micro, _ = metrics.roc_curve(y_bin.ravel(), proba.ravel())
plt.plot(fpr_micro, tpr_micro, "--", lw=2, label=f"micro (AUC = {metrics.auc(fpr_micro, tpr_micro):.3f})")
plt.plot(fpr_grid, np.mean(interp_tprs, axis=0), ":", lw=2, label=f"macro (AUC = {np.mean(class_aucs):.3f})")
plt.plot([0, 1], [0, 1], color="grey", lw=1)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC-AUC кривые (One-vs-Rest) — {best_name}")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

### 10.3 Работа с сильным дисбалансом (`class_weight`, подбор порога и `SMOTE`)
*Порог вероятности всегда подбираем на валидационной части `train` (НЕ на `test`!), а `SMOTE` оборачиваем в `imblearn.pipeline`, чтобы синтетика создавалась только в обучающем фолде.*

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
    X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train
)

rare_cls = y_train.value_counts().idxmin()
y_tr_bin = (y_tr_sub == rare_cls).astype(int)
y_val_bin = (y_val_sub == rare_cls).astype(int)

# Вариант 1: взвешивание классов class_weight="balanced"
bal_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(class_weight="balanced", max_iter=1000)),
]).fit(X_tr_sub, y_tr_bin)

val_prob = bal_pipe.predict_proba(X_val_sub)[:, 1]
prec, rec, thr = metrics.precision_recall_curve(y_val_bin, val_prob)
f1_vals = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
best_thr = thr[np.argmax(f1_vals)]
print(f"Класс '{rare_cls}' | PR-AUC (val): {metrics.auc(rec, prec):.4f} | Оптимальный порог F1: {best_thr:.3f}")

# Вариант 2 (опционально, pip install imbalanced-learn): SMOTE строго внутри pipeline
# from imblearn.over_sampling import SMOTE
# from imblearn.pipeline import Pipeline as ImbPipeline
# smote_pipe = ImbPipeline([("prep", preprocessor), ("smote", SMOTE(random_state=SEED)), ("model", LogisticRegression(max_iter=1000))])
```

### 10.4 Интерпретация модели: `permutation_importance` и `SHAP` (график пчелиного роя)
*`permutation_importance` работает для любой модели без доп. пакетов; `SHAP` строит график пчелиного роя (`beeswarm`), показывая силу и знак влияния каждого признака.*

```python
from sklearn.inspection import permutation_importance

perm = permutation_importance(
    best_model, X_test, y_test, n_repeats=5, random_state=SEED, scoring=SCORING, n_jobs=-1
)
perm_s = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
display(perm_s.head(10).rename("Permutation_Importance").round(4))

perm_s.head(10).sort_values().plot.barh(figsize=(7, 3.5), title=f"Permutation Importance ({best_name})")
plt.tight_layout()
plt.show()
```

#### Опционально — SHAP-анализ (`TreeExplainer` / `LinearExplainer` + график пчелиного роя)
*Для деревьев берите `TreeExplainer`, для линейных — `LinearExplainer`; для многоклассовой задачи указываем индекс нужного класса `[:, :, class_idx]`.*

```python
# Требуется: pip install shap
import shap

# Пример на обученном RandomForest из fitted_searches (подходит для любых деревьев/бустинга)
tree_pipe = fitted_searches["RandomForest"].best_estimator_
X_shap_sample = pd.DataFrame(
    tree_pipe["prep"].transform(X_test.iloc[:100]),
    columns=tree_pipe["prep"].get_feature_names_out(),
)

explainer = shap.TreeExplainer(tree_pipe["model"])
shap_exp = explainer(X_shap_sample)

# Если классов > 2, выбираем нужный класс (например, индекс 0 или интересующий класс риска)
if shap_exp.values.ndim == 3:
    shap.plots.beeswarm(shap_exp[:, :, 0], max_display=10)
else:
    shap.plots.beeswarm(shap_exp, max_display=10)
```

## 11. Сохранение модели, прогнозов и архива

**Краткая теория:** сохраняем весь `Pipeline` целиком (препроцессор + модель) вместе со списком
исходных колонок `feature_cols` — тогда при загрузке модель сразу принимает сырые данные без
ручного повторения предобработки.

| Что нужно | Вариант |
|---|---|
| Сохранить модель (рекомендуется для `scikit-learn`) | **Вариант 11А — `joblib`** |
| Сохранить стандартной библиотекой Python | **Вариант 11Б — `pickle`** |
| Экспортировать файл прогнозов `(ID_COL, predict)` и собрать `.zip` | **Блок 11В** |

### Вариант 11А — Сохранение и проверка загрузки через `joblib`
*Сохраняем словарь `artifact` и сразу проверяем, что прогнозы до и после загрузки полностью совпадают.*

```python
artifact = {
    "pipeline": best_model,
    "feature_cols": list(X_train.columns),
    "classes": list(best_model.classes_),
    "id_col": ID_COL,
    "target_col": TARGET_COL,
}

joblib.dump(artifact, "best_model.joblib")

loaded = joblib.load("best_model.joblib")
check_preds = loaded["pipeline"].predict(X_test.head())
assert np.array_equal(check_preds, best_model.predict(X_test.head()))
print("Модель загружена корректно. Пример прогнозов:", check_preds)
```

### Вариант 11Б — Сохранение и проверка через `pickle`
*Альтернатива без `joblib` (встроенная библиотека Python).*

```python
with open("best_model.pkl", "wb") as f:
    pickle.dump(artifact, f)

with open("best_model.pkl", "rb") as f:
    loaded_pkl = pickle.load(f)

print("Проверка pickle:", loaded_pkl["pipeline"].predict(X_test.head()))
```

### Блок 11В — Файл прогнозов (`ID_COL`, `predict`) и упаковка архива `.zip`
*Формирует итоговый CSV с двумя колонками и упаковывает таблицы вместе с моделью в один архив.*

```python
id_values = test_df[ID_COL].values if ID_COL and ID_COL in test_df.columns else test_df.index
predictions_df = pd.DataFrame({
    ID_COL or "id": id_values,
    "predict": best_model.predict(X_test),
})
predictions_df.to_csv("predictions.csv", index=False)
display(predictions_df.head())

files_to_pack = ["train_processed.csv", "test_processed.csv", "best_model.joblib"]
with ZipFile("results.zip", "w", ZIP_DEFLATED) as zf:
    for path in files_to_pack:
        if Path(path).exists():
            zf.write(path)
    for info in zf.infolist():
        print(f"В архиве: {info.filename} ({info.file_size} байт)")
```
