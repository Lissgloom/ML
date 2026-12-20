# Справочник-шаблон: регрессия

Пошаговый конструктор по всем этапам табличной регрессии с краткой теорией, таблицами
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
10. [Оценка на тесте, контроль переобучения, спецприёмы и SHAP](#10-оценка-на-тесте-контроль-переобучения-спецприёмы-и-shap)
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

TARGET_COL = "target"        # имя числовой целевой колонки
ID_COL = "record_id"         # идентификатор строки (или None)
GROUP_COL = "group_id"       # ключ группы/объекта для группового сплита (или None)
TIME_COL = "timestamp"       # колонка даты/времени для временного сплита (или None)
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

### Блок 2.1 — Первичный осмотр, очистка числовой цели и проверка асимметрии
*Очищаем мусорные строки (`regex=True`), приводим цель `y` к числу, убираем бесконечности/пропуски и смотрим перекос (`skewness`): при сильном правом хвосте (`skew > 1`) позже стоит проверить `log1p`.*

```python
df = df.replace(r"^\s*(?:----|-|\?)?\s*$", np.nan, regex=True)

# Приводим целевую переменную к числу (убирая лишние символы, если они есть)
if df[TARGET_COL].dtype == "object":
    df[TARGET_COL] = (
        df[TARGET_COL].astype(str).str.replace(r"[\s,%$]", "", regex=True)
    )
df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
df[TARGET_COL] = df[TARGET_COL].replace([np.inf, -np.inf], np.nan)

print("Размер таблицы:", df.shape)
print("Полных дубликатов:", df.duplicated().sum())
if ID_COL and ID_COL in df.columns:
    print(f"Дубликатов по {ID_COL}:", df.duplicated(subset=[ID_COL]).sum())
df.info()

before = len(df)
df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
print(f"Удалено строк без числовой цели: {before - len(df)}")
print("Асимметрия цели (skewness):", round(df[TARGET_COL].skew(), 3))
display(df[TARGET_COL].describe())
```

### Опционально — перевод интервальной текстовой цели в число
*Пригодится, если цель задана текстовыми интервалами (например, `<20%`, `20-40%`, `40-60%`), а задача решается как регрессия.*

```python
# Пример перевода текстовых интервалов в середины интервалов (раскомментируйте при необходимости):
# interval_map = {"< 20%": 10, "20-40%": 30, "40-60%": 50, "60-80%": 70, "> 80%": 90}
# df[TARGET_COL] = df["raw_interval_col"].str.strip().map(interval_map)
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
# Гистограмма и boxplot целевой переменной
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
sns.histplot(y, bins=30, kde=True, ax=axes[0])
axes[0].set_title(f"Гистограмма {TARGET_COL}")
sns.boxplot(x=y, ax=axes[1])
axes[1].set_title(f"Ящик с усами {TARGET_COL}")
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
| Независимые строки (i.i.d.), ровный таргет | **Вариант 4А — Случайное** | Наблюдения независимы, случайный сплит 80/20 даёт несмещённую оценку |
| Скошенная цель с длинным хвостом | **Вариант 4Б — Стратификация по квантилям** | Сохраняет одинаковую долю малых, средних и крупных значений цели |
| У одного объекта/клиента много строк (`GROUP_COL`) | **Вариант 4В — Групповое** | Исключает утечку по сущности между `train` и `test` |
| Временные ряды (`TIME_COL`), прогноз вперёд | **Вариант 4Г — Временное** | Обучение строго на прошлом, тест на будущем без перемешивания |
| Нужна отдельная валидация (early stopping / стекинг) | **Вариант 4Д — Train / Val / Test (60/20/20)** | Настраиваем доп. шаги на `val`, финальный замер — 1 раз на `test` |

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

### Вариант 4Б — Стратификация по квантильным бинам цели (`pd.qcut`)
*Сохраняет одинаковую долю дешёвых/средних/дорогих (или малых/больших) значений в `train` и `test`.*

```python
from sklearn.model_selection import train_test_split

y_bins = pd.qcut(dataset[TARGET_COL], q=5, duplicates="drop")
train_df, test_df = train_test_split(
    dataset, test_size=0.2, random_state=SEED, stratify=y_bins
)
print("train:", train_df.shape, "| test:", test_df.shape)
```

### Вариант 4В — Групповое разбиение (`GroupShuffleSplit`)
*Исключает утечку, когда у одного объекта/клиента несколько записей.*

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

### Вариант 4Г — Временное разбиение (без перемешивания)
*Для данных с датой/временем: обучение на прошлом, проверка строго на будущем.*

```python
dataset_sorted = dataset.sort_values(TIME_COL).reset_index(drop=True)
split_idx = int(len(dataset_sorted) * 0.8)

train_df = dataset_sorted.iloc[:split_idx].copy()
test_df = dataset_sorted.iloc[split_idx:].copy()
print("train:", train_df.shape, "| test:", test_df.shape)
```

### Вариант 4Д — Тройное разбиение Train / Val / Test (60/20/20)
*Удобно для ранней остановки бустинга или стекинга без подглядывания в `test`.*

```python
from sklearn.model_selection import train_test_split

train_val_df, test_df_3way = train_test_split(dataset, test_size=0.2, random_state=SEED)
train_df_3way, val_df_3way = train_test_split(train_val_df, test_size=0.25, random_state=SEED)
print("train / val / test:", train_df_3way.shape, val_df_3way.shape, test_df_3way.shape)
```

### Проверка квантилей цели и выделение `X_train`, `X_test`, `y_train`, `y_test`
*Сравниваем среднее, медиану и квантили цели в двух выборках.*

```python
display(pd.DataFrame({
    "train": train_df[TARGET_COL].describe(),
    "test": test_df[TARGET_COL].describe(),
}).round(3))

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
# Пример фильтрации физически невозможных значений цели (раскомментируйте при необходимости):
# train_df = train_df[train_df[TARGET_COL] > 0].copy()
# test_df = test_df[test_df[TARGET_COL] > 0].copy()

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
    te = TargetEncoder(target_type="continuous", smooth="auto", random_state=SEED)
    X_train_te = te.fit_transform(X_train[cat_cols].fillna("missing"), y_train)
    X_test_te = te.transform(X_test[cat_cols].fillna("missing"))
    print("Размер после TargetEncoder:", X_train_te.shape, X_test_te.shape)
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
| Вход ↔ Вход | **Спирмен / Кендалл** | Монотонная ранговая связь, устойчива к выбросам |
| Вход ↔ Вход | **VIF** | Мультиколлинеарность (`VIF > 5–10` делает веса линейной регрессии нестабильными) |
| Вход ↔ Цель | **Пирсон / Спирмен с `y`** | Показывает силу и знак (+ / −) связи признака с целью |
| Вход ↔ Цель | **`f_regression`** | Статистическая значимость линейного эффекта |
| Вход ↔ Цель | **Взаимная информация (MI)** | Улавливает сложные нелинейные зависимости с целью |
| Вход ↔ Цель | **Random Forest Importance** | Вклад признака в уменьшение ошибки с учётом взаимодействий |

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
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression, mutual_info_regression

# 1. Корреляции с целью
pearson_y = X_analysis.corrwith(y_analysis, method="pearson")
spearman_y = X_analysis.corrwith(y_analysis, method="spearman")

# 2. F-статистика линейного эффекта
f_stat, _ = f_regression(X_analysis, y_analysis)

# 3. Взаимная информация (нелинейные связи)
is_discrete = X_analysis.columns.str.startswith("cat__")
mi_scores = mutual_info_regression(
    X_analysis, y_analysis, discrete_features=is_discrete, random_state=SEED
)

# 4. Важность признаков через случайный лес
rf_eval = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
rf_eval.fit(X_analysis, y_analysis)

target_scores = pd.DataFrame({
    "Abs_Pearson": pearson_y.abs(),
    "Abs_Spearman": spearman_y.abs(),
    "F_stat": f_stat,
    "Mutual_Info": mi_scores,
    "RF_Importance": rf_eval.feature_importances_,
}, index=X_analysis.columns)

target_scores["Mean_Rank"] = target_scores.rank(pct=True).mean(axis=1)
target_scores = target_scores.sort_values("Mean_Rank", ascending=False)
display(target_scores.head(12).round(4))
```

*Визуализируем топ-10 признаков по каждому критерию и график связи сильнейшего признака с целью.*

```python
methods_to_plot = ["Abs_Spearman", "F_stat", "Mutual_Info", "RF_Importance"]
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for col, ax in zip(methods_to_plot, axes.flat):
    target_scores[col].nlargest(10).sort_values().plot.barh(ax=ax, title=col)
plt.tight_layout()
plt.show()

# Диаграмма рассеяния с линией тренда для лидера
top_feat = target_scores.index[0]
plt.figure(figsize=(6.5, 4))
sns.regplot(x=X_analysis[top_feat], y=y_analysis, scatter_kws={"alpha": 0.5, "s": 20})
plt.title(f"Зависимость {TARGET_COL} от {top_feat}")
plt.tight_layout()
plt.show()
```

#### Опционально — Автоматический отбор признаков (`SelectKBest` и `RFE`)
*Полезно, если признаков слишком много и хочется проверить качество на компактном подмножестве.*

```python
from sklearn.feature_selection import RFE, SelectKBest, f_regression
from sklearn.linear_model import Ridge

k_top = min(10, X_analysis.shape[1])
# Filter-метод: отбор k лучших по f_regression
kbest = SelectKBest(score_func=f_regression, k=k_top).fit(X_analysis, y_analysis)
print("Top-K (SelectKBest):", X_analysis.columns[kbest.get_support()].tolist())

# Wrapper-метод: рекурсивное исключение признаков (RFE)
rfe = RFE(Ridge(alpha=1.0), n_features_to_select=k_top).fit(X_analysis, y_analysis)
print("Top-K (RFE):", X_analysis.columns[rfe.get_support()].tolist())
```

## 9. Baseline, кросс-валидация, пул моделей и настройка гиперпараметров

**Краткая теория:**
- **Baseline (`DummyRegressor`)** — точка отсчёта: `strategy="mean"` оптимальна для MSE/RMSE (`R² = 0`), `strategy="median"` — для MAE.
- **Пул моделей (Bias vs Variance):**
  - *Линейные:* `LinearRegression` (ориентир), `Ridge` (L2 сжимает веса при мультиколлинеарности), `Lasso` (L1 зануляет неважные признаки), `ElasticNet` (L1 + L2).
  - *Метрические / ядерные (`KNN`, `SVR`)* — ловят нелинейности, требуют скалирования.
  - *Бэггинг (`RandomForest`, `ExtraTrees`)* — усредняют деревья, **снижают дисперсию (Variance)**.
  - *Бустинг (`HistGradientBoosting`, `CatBoost`, `XGBoost`, `LightGBM`)* — последовательно исправляют ошибки, **снижают смещение (Bias)**.
- **Кросс-валидация + `Pipeline`:** весь препроцессинг обучается строго внутри фолдов CV.
- **Поиск гиперпараметров:** `GridSearchCV` → `RandomizedSearchCV` → **`Optuna` (TPE)**.

### 9.1 Выбор схемы кросс-валидации (выполните 1 нужную ячейку)
| Ситуация | Схема CV |
|---|---|
| Обычная регрессия | **Вариант 9.1А — `KFold`** |
| Есть группы `GROUP_COL` | **Вариант 9.1Б — `GroupKFold`** |
| Временные ряды | **Вариант 9.1В — `TimeSeriesSplit`** |

```python
# Вариант 9.1А — KFold (стандарт для регрессии)
from sklearn.model_selection import KFold

cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_splits = list(cv.split(X_train, y_train))
```

```python
# Вариант 9.1Б — GroupKFold (если есть GROUP_COL)
from sklearn.model_selection import GroupKFold

cv = GroupKFold(n_splits=5)
cv_splits = list(cv.split(X_train, y_train, groups=train_df[GROUP_COL]))
```

```python
# Вариант 9.1В — TimeSeriesSplit (для временных рядов)
from sklearn.model_selection import TimeSeriesSplit

cv = TimeSeriesSplit(n_splits=5)
cv_splits = list(cv.split(X_train))
```

### 9.2 Baseline-модель (`DummyRegressor`)
*Фиксируем базовый ориентир ошибки на кросс-валидации для `mean` и `median`.*

```python
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import cross_val_score

SCORING = "neg_root_mean_squared_error"  # альтернативы: "neg_mean_absolute_error", "r2"

for strat in ["mean", "median"]:
    dummy = DummyRegressor(strategy=strat)
    sc = -cross_val_score(dummy, X_train, y_train, cv=cv_splits, scoring=SCORING)
    print(f"Dummy ({strat:6s}) | CV RMSE: {sc.mean():.4f} ± {sc.std():.4f}")
```

### 9.3 Обучение пула моделей и подбор гиперпараметров

#### Вариант 9.3А — Полный перебор (`GridSearchCV`) для всего пула моделей
*Каждая модель обёрнута в `Pipeline`, лучшая выбирается строго по метрике кросс-валидации.*

```python
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR

models_grid = {
    "Dummy": (DummyRegressor(), {"strategy": ["mean", "median"]}),
    "Linear": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"alpha": [0.1, 1.0, 10.0]}),
    "Lasso": (Lasso(max_iter=5000), {"alpha": [0.01, 0.1, 1.0]}),
    "ElasticNet": (ElasticNet(max_iter=5000), {"alpha": [0.01, 0.1], "l1_ratio": [0.3, 0.7]}),
    "SVR_RBF": (SVR(), {"C": [1.0, 10.0]}),
    "RandomForest": (
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [8, None]},
    ),
    "ExtraTrees": (
        ExtraTreesRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": [100, 200], "max_depth": [8, None]},
    ),
    "HistGB": (
        HistGradientBoostingRegressor(random_state=SEED),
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
        "CV_RMSE": -search.best_score_,
        "CV_std": search.cv_results_["std_test_score"][search.best_index_],
        "Лучшие параметры": search.best_params_,
    })

cv_table = pd.DataFrame(cv_rows).sort_values("CV_RMSE", ascending=True)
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
    ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1)),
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
print("Лучший CV RMSE:", round(-rand_search.best_score_, 4), "| Параметры:", rand_search.best_params_)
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
        ("model", RandomForestRegressor(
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
print("Optuna best CV RMSE:", round(-study.best_value, 4), "| Параметры:", study.best_params)

# Обучаем найденную лучшую модель на всей обучающей выборке
optuna_best = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestRegressor(**study.best_params, random_state=SEED, n_jobs=-1)),
]).fit(X_train, y_train)
```

#### Вариант 9.3Г (опционально) — Градиентный бустинг (`CatBoost`, `XGBoost`, `LightGBM`)
*Сравнение трёх популярных библиотек бустинга на тех же фолдах CV.*

```python
# Требуются: pip install catboost xgboost lightgbm
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score

boosters = {
    "CatBoost": CatBoostRegressor(iterations=150, verbose=False, random_seed=SEED),
    "XGBoost": XGBRegressor(n_estimators=150, random_state=SEED),
    "LightGBM": LGBMRegressor(n_estimators=150, verbosity=-1, random_state=SEED),
}

for name, reg in boosters.items():
    pipe = Pipeline([("prep", preprocessor), ("model", reg)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv_splits, scoring=SCORING)
    print(f"{name:10s} | CV RMSE: {-scores.mean():.4f} ± {scores.std():.4f}")
```

## 10. Оценка на тесте, контроль переобучения, спецприёмы и SHAP

**Краткая теория (метрики регрессии, переобучение и SHAP):**
- **MAE** — средняя ошибка в единицах цели, устойчива к выбросам.
- **RMSE** — сильнее штрафует за крупные промахи; сравнение `RMSE / MAE` показывает наличие редких сильных ошибок.
- **R²** — доля объяснённой дисперсии (`R² = 0` — уровень `Dummy(mean)`, `R² < 0` — модель хуже константы).
- **MAPE** — относительная ошибка в % (неприменима при `y = 0`, сильнее штрафует за завышение).
- **Контроль переобучения:** `Train_RMSE << Test_RMSE` = переобучение (High Variance); обе ошибки высокие = недообучение (High Bias).
- **SHAP Beeswarm plot:** ось Y — признаки по важности сверху вниз; ось X — вклад в числовой прогноз (`>0` увеличивает, `<0` уменьшает); цвет — значение признака (красный = высокое, синий = низкое).

### 10.1 Сводная оценка всех моделей на тесте, контроль переобучения и графики остатков
*Считаем все 5 метрик, проверяем переобучение (`Train` vs `CV` vs `Test`) и строим диагностику остатков.*

```python
from sklearn import metrics

nonzero_mask = y_test != 0
test_rows = []

for name, search in fitted_searches.items():
    y_pred = search.predict(X_test)
    mse = metrics.mean_squared_error(y_test, y_pred)
    mape = (
        metrics.mean_absolute_percentage_error(y_test[nonzero_mask], y_pred[nonzero_mask]) * 100
        if nonzero_mask.any()
        else np.nan
    )
    test_rows.append({
        "Модель": name,
        "MAE": metrics.mean_absolute_error(y_test, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAPE_%": mape,
        "R2": metrics.r2_score(y_test, y_pred),
    })

test_table = pd.DataFrame(test_rows).set_index("Модель").sort_values("RMSE", ascending=True)
display(test_table.round(4))

# Контроль переобучения: Train vs CV vs Test + сравнение с Dummy
y_pred_tr = best_model.predict(X_train)
y_pred_te = best_model.predict(X_test)
rmse_tr = np.sqrt(metrics.mean_squared_error(y_train, y_pred_tr))
rmse_cv = -fitted_searches[best_name].best_score_
rmse_te = np.sqrt(metrics.mean_squared_error(y_test, y_pred_te))
rmse_dummy = test_table.loc["Dummy", "RMSE"]

print(f"Контроль переобучения ({best_name}):")
print(f"  Train RMSE: {rmse_tr:.4f} | CV RMSE: {rmse_cv:.4f} | Test RMSE: {rmse_te:.4f}")
print(f"  Снижение ошибки относительно Dummy на Test: {rmse_dummy - rmse_te:+.4f}")

# Диагностические графики: Факт vs Прогноз, Остатки vs Прогноз, Распределение остатков
residuals = y_test - y_pred_te
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
limits = [min(y_test.min(), y_pred_te.min()), max(y_test.max(), y_pred_te.max())]

axes[0].scatter(y_test, y_pred_te, alpha=0.5, s=20)
axes[0].plot(limits, limits, "k--")
axes[0].set(xlabel="Факт", ylabel="Прогноз", title=f"Факт vs Прогноз ({best_name})")

axes[1].scatter(y_pred_te, residuals, alpha=0.5, s=20)
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set(xlabel="Прогноз", ylabel="Остаток (Факт - Прогноз)", title="Остатки vs Прогноз")

sns.histplot(residuals, bins=25, kde=True, ax=axes[2])
axes[2].axvline(0, color="black", linestyle="--")
axes[2].set(xlabel="Остаток", title="Распределение остатков")

plt.tight_layout()
plt.show()
```

### 10.2 Специальные приёмы регрессии

| Ситуация | Какой вариант брать |
|---|---|
| Положительная цель с длинным правым хвостом (`skew > 1`) | **Вариант 10.2А — `TransformedTargetRegressor(log1p)`** |
| Нелинейность в линейных моделях | **Вариант 10.2Б — `PolynomialFeatures` + `Ridge`** |
| В целевой переменной `y` есть сильные выбросы | **Вариант 10.2В — Робастная `HuberRegressor`** |
| Много нулей в цели (например, «купил ли → на какую сумму») | **Вариант 10.2Г — Двухэтапная модель (Hurdle)** |

#### Вариант 10.2А — Логарифмирование положительной скошенной цели (`log1p` / `expm1`)
*Учит модель на `log(1 + y)`, но прогнозы автоматически возвращает в исходных единицах.*

```python
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import cross_val_score

if y_train.min() >= 0:
    log_model = TransformedTargetRegressor(
        regressor=clone(best_model), func=np.log1p, inverse_func=np.expm1
    )
    cv_rmse_log = -cross_val_score(log_model, X_train, y_train, cv=cv_splits, scoring=SCORING).mean()
    log_model.fit(X_train, y_train)
    test_rmse_log = np.sqrt(metrics.mean_squared_error(y_test, log_model.predict(X_test)))
    print(f"С log1p — CV RMSE: {cv_rmse_log:.4f} | Test RMSE: {test_rmse_log:.4f}")
```

#### Вариант 10.2Б — Полиномиальные признаки для линейной модели (`PolynomialFeatures`)
*Добавляет квадраты и попарные произведения чисел, позволяя `Ridge` описывать кривизну.*

```python
from sklearn.preprocessing import PolynomialFeatures

poly_num = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler()),
])
poly_prep = ColumnTransformer([("num", poly_num, num_cols), ("cat", cat_pipeline, cat_cols)])
poly_ridge = Pipeline([("prep", poly_prep), ("model", Ridge(alpha=1.0))]).fit(X_train, y_train)

poly_rmse = np.sqrt(metrics.mean_squared_error(y_test, poly_ridge.predict(X_test)))
print(f"Ridge + PolynomialFeatures(2) Test RMSE: {poly_rmse:.4f}")
```

#### Вариант 10.2В — Робастная регрессия (`HuberRegressor`)
*Штрафует малые ошибки квадратично (как MSE), а крупные выбросы — линейно (как MAE).*

```python
from sklearn.linear_model import HuberRegressor

huber_pipe = Pipeline([("prep", preprocessor), ("model", HuberRegressor(max_iter=500))])
huber_pipe.fit(X_train, y_train)
huber_rmse = np.sqrt(metrics.mean_squared_error(y_test, huber_pipe.predict(X_test)))
print(f"HuberRegressor Test RMSE: {huber_rmse:.4f}")
```

#### Вариант 10.2Г — Двухэтапная модель (Hurdle: классификатор `y > 0` + регрессор + сквозная метрика)
*Если в цели много нулей, сначала предсказываем факт события (>0), затем его величину — и обязательно считаем общую сквозную метрику на `test`.*

```python
# Раскомментируйте, если в целевой переменной заметная доля точных нулей (y == 0):
# from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
#
# # Этап 1: бинарный классификатор (0 vs >0)
# clf_stage = Pipeline([("prep", preprocessor), ("model", RandomForestClassifier(random_state=SEED))])
# clf_stage.fit(X_train, (y_train > 0).astype(int))
#
# # Этап 2: регрессор строго на положительных объектах
# pos_tr = y_train > 0
# reg_stage = Pipeline([("prep", preprocessor), ("model", RandomForestRegressor(random_state=SEED))])
# reg_stage.fit(X_train[pos_tr], y_train[pos_tr])
#
# # Сквозной прогноз и сквозная метрика на test
# prob_pos = clf_stage.predict_proba(X_test)[:, 1]
# pred_val = reg_stage.predict(X_test)
# combined_pred = prob_pos * pred_val  # или (prob_pos >= 0.5) * pred_val
# print("Сквозной RMSE:", np.sqrt(metrics.mean_squared_error(y_test, combined_pred)))
```

### 10.3 Интерпретация модели: `permutation_importance` и `SHAP` (график пчелиного роя)
*`permutation_importance` оценивает падение качества при перемешивании каждого признака; `SHAP` показывает направление и величину вклада.*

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

#### Опционально — SHAP-анализ (`TreeExplainer` + график пчелиного роя)
*Ось Y — важность признаков, ось X — сдвиг прогноза в единицах цели, цвет — реальное значение признака.*

```python
# Требуется: pip install shap
import shap

tree_pipe = fitted_searches["RandomForest"].best_estimator_
X_shap_sample = pd.DataFrame(
    tree_pipe["prep"].transform(X_test.iloc[:100]),
    columns=tree_pipe["prep"].get_feature_names_out(),
)

explainer = shap.TreeExplainer(tree_pipe["model"])
shap_exp = explainer(X_shap_sample)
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
    "id_col": ID_COL,
    "target_col": TARGET_COL,
}

joblib.dump(artifact, "best_model.joblib")

loaded = joblib.load("best_model.joblib")
check_preds = loaded["pipeline"].predict(X_test.head())
assert np.allclose(check_preds, best_model.predict(X_test.head()))
print("Модель загружена корректно. Пример прогнозов:", np.round(check_preds, 3))
```

### Вариант 11Б — Сохранение и проверка через `pickle`
*Альтернатива без `joblib` (встроенная библиотека Python).*

```python
with open("best_model.pkl", "wb") as f:
    pickle.dump(artifact, f)

with open("best_model.pkl", "rb") as f:
    loaded_pkl = pickle.load(f)

print("Проверка pickle:", np.round(loaded_pkl["pipeline"].predict(X_test.head()), 3))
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
