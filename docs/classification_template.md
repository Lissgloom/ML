# Классификация универсальные примеры

Настройте пути и роли полей в каждой ячейке.

## Оглавление

- [Шаблон загрузка и схема](#шаблон-загрузка-и-схема)
- [Шаблон разделение](#шаблон-разделение)
- [Шаблон пропуски дубликаты и кодирование](#шаблон-пропуски-дубликаты-и-кодирование)
- [Шаблон выбросы аномалии и снижение размерности](#шаблон-выбросы-аномалии-и-снижение-размерности)
- [Шаблон генерация признаков и типы](#шаблон-генерация-признаков-и-типы)
- [Шаблон корреляции и VIF](#шаблон-корреляции-и-vif)
- [Шаблон связь признаков с целью](#шаблон-связь-признаков-с-целью)
- [Шаблон обучение подбор и тестовая оценка](#шаблон-обучение-подбор-и-тестовая-оценка)
- [Шаблон Optuna](#шаблон-optuna)
- [Шаблон SHAP](#шаблон-shap)
- [Шаблон сохранение модели](#шаблон-сохранение-модели)
- [Дополнительные модели и ансамбли](#дополнительные-модели-и-ансамбли)
- [CatBoost XGBoost и LightGBM](#catboost-xgboost-и-lightgbm)
- [Отбор и проекции признаков](#отбор-и-проекции-признаков)
- [Собственные алгоритмы и метрики](#собственные-алгоритмы-и-метрики)
- [Полносвязная сеть Keras](#полносвязная-сеть-keras)
- [Автоматическое сравнение PyCaret](#автоматическое-сравнение-pycaret)
- [Дисбаланс классов и порог решения](#дисбаланс-классов-и-порог-решения)
- [Кластеризация](#кластеризация)
- [Альтернативный поиск гиперпараметров](#альтернативный-поиск-гиперпараметров)

## Шаблон загрузка и схема

Один файл или объединение с таблицей меток. Настройте роли полей. Для регрессии приведите цель к числовому виду.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted

print(df.shape)
display(df.head())
df.info()
display(df[TARGET_COL].value_counts(dropna=False).head(20))
field_dictionary = pd.DataFrame({
    "поле": df.columns,
    "описание": [c.replace("_", " ") for c in df.columns],
    "тип": df.dtypes.astype(str).values,
    "роль": ["цель" if c == TARGET_COL else
             "служебное поле" if c in (ID_COL, GROUP_COL) else "признак"
             for c in df.columns],
})
display(field_dictionary)
statistics = df.describe(include="all").T
statistics["unique_count"] = df.nunique()
statistics["missing_share"] = df.isna().mean()
display(statistics)

from dataclasses import dataclass

@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    nullable: bool = True

schema = [Field(TARGET_COL, "any", False)]
schema.extend(Field(col, "number" if pd.api.types.is_numeric_dtype(df[col])
                    else "string") for col in feature_cols)

def validate_frame(frame, fields):
    errors = []
    for field in fields:
        if field.name not in frame:
            errors.append(f"Нет поля {field.name}")
            continue
        series = frame[field.name]
        if not field.nullable and series.isna().any():
            errors.append(f"Пропуски в поле {field.name}")
        if field.kind == "number" and not pd.api.types.is_numeric_dtype(series):
            errors.append(f"Ожидается числовой тип: {field.name}")
        if field.kind == "string" and not series.dropna().map(
                lambda value: isinstance(value, str)).all():
            errors.append(f"Ожидается строковый тип: {field.name}")
    if errors:
        raise ValueError("; ".join(errors))

validate_frame(df, schema)
display(pd.DataFrame([vars(field) for field in schema]))
```

## Шаблон разделение

Случайная схема подходит независимым объектам, стратификация сохраняет доли классов, групповая схема исключает пересечение групп.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)
```

## Шаблон пропуски дубликаты и кодирование

Мусорные значения задаются по смыслу поля. Сравните восстановление на скрытых известных значениях и выберите преобразователь.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

MASK_SHARE = 0.15
if num_cols:
    # Искусственные пропуски только среди известных значений обучающей выборки.
    scaled = StandardScaler().fit_transform(X_train[num_cols])
    rng = np.random.default_rng(SEED)
    mask = (rng.random(scaled.shape) < MASK_SHARE) & np.isfinite(scaled)
    masked = scaled.copy()
    masked[mask] = np.nan
    methods = {
        "Mean": SimpleImputer(strategy="mean", keep_empty_features=True),
        "Median": SimpleImputer(strategy="median", keep_empty_features=True),
        "KNN": KNNImputer(n_neighbors=5, keep_empty_features=True),
        "MICE": IterativeImputer(random_state=SEED, keep_empty_features=True),
    }
    rows = []
    for name, imputer in methods.items():
        restored = imputer.fit_transform(masked)
        if mask.any():
            rows.append({"method": name,
                         "MAE": mean_absolute_error(scaled[mask], restored[mask]),
                         "RMSE": mean_squared_error(scaled[mask], restored[mask]) ** 0.5})
    display(pd.DataFrame(rows).sort_values("MAE") if rows else pd.DataFrame(rows))
display(X_train.isna().agg(["sum", "mean"]).T)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)

print(preprocessor.fit_transform(X_train).shape)
```

**Кодирование целевых классов.**

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted

from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)

from sklearn.preprocessing import LabelEncoder

if TASK == "classification":
    target_encoder = LabelEncoder().fit(y_train)
    mapping = dict(zip(
        target_encoder.classes_, target_encoder.transform(target_encoder.classes_)
    ))
    print("Коды классов:", mapping)
    encoded_train = target_encoder.transform(y_train)
    # Для теста проверяем отсутствие неизвестных классов перед преобразованием.
    unknown = set(y_test) - set(target_encoder.classes_)
    if not unknown:
        encoded_test = target_encoder.transform(y_test)
        print("Обратное преобразование:", target_encoder.inverse_transform(encoded_test[:5]))
```

**Кодирование по целевой переменной.**

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted

from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)

from sklearn.preprocessing import TargetEncoder

if cat_cols:
    # fit_transform использует внутреннее разбиение для обучающих строк.
    encoder = TargetEncoder(target_type="auto", cv=3, random_state=SEED)
    train_encoded = encoder.fit_transform(X_train[cat_cols], y_train)
    test_encoded = encoder.transform(X_test[cat_cols])
    print("Размеры:", train_encoded.shape, test_encoded.shape)
    # При подборе модели этот кодировщик следует поместить внутрь Pipeline.
```

## Шаблон выбросы аномалии и снижение размерности

Сравните IQR и Z, найдите пересечение двух алгоритмов аномалий, проверьте PCA и t-SNE. Решение об удалении принимается на обучении.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid", palette="muted")
IQR_FACTOR = 1.5
Z_LIMIT = 3
CONTAMINATION = 0.05

if num_cols:
    numeric = X_train[num_cols]
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
    iqr_flags = numeric.lt(lower) | numeric.gt(upper)
    z = (numeric - numeric.mean()) / numeric.std().replace(0, np.nan)
    display(pd.DataFrame({"IQR": iqr_flags.sum(), "Z": z.abs().gt(Z_LIMIT).sum()}))
    for col in num_cols[:6]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        sns.histplot(numeric[col], ax=axes[0], color="steelblue")
        for bound in (lower[col], upper[col]):
            axes[0].axvline(bound, color="crimson", linestyle="--")
        sns.boxplot(x=numeric[col], ax=axes[1], color="steelblue")
        fig.tight_layout()
        plt.show()
    # Пороги определены по обучающей выборке.
    clipped_train = numeric.clip(lower, upper, axis=1)
    clipped_test = X_test[num_cols].clip(lower, upper, axis=1)
    matrix = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(numeric)
    matrix = StandardScaler().fit_transform(matrix)
    if len(matrix) >= 3:
        if_flags = IsolationForest(contamination=CONTAMINATION, random_state=SEED)
        isolated = if_flags.fit_predict(matrix) == -1
        lof = LocalOutlierFactor(n_neighbors=min(20, len(matrix) - 1),
                                 contamination=CONTAMINATION)
        local = lof.fit_predict(matrix) == -1
        consensus = isolated & local
        print("IF, LOF, пересечение:", isolated.sum(), local.sum(), consensus.sum())
        if matrix.shape[1] >= 2:
            pca = PCA(n_components=2).fit_transform(matrix)
            tsne = TSNE(n_components=2, perplexity=min(30, len(matrix)-1),
                        random_state=SEED, init="random").fit_transform(matrix)
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for points, ax, name in [(pca, axes[0], "PCA"), (tsne, axes[1], "t-SNE")]:
                ax.scatter(points[:, 0], points[:, 1], c=consensus, cmap="coolwarm")
                ax.set_title(name)
            plt.show()
```

**Альтернативные алгоритмы из практики.**

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted

from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)

from sklearn.cluster import DBSCAN
from sklearn.svm import OneClassSVM
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

if num_cols and len(X_train) >= 5:
    values = SimpleImputer(strategy="median", keep_empty_features=True)
    matrix = values.fit_transform(X_train[num_cols])
    matrix = StandardScaler().fit_transform(matrix)
    svm = OneClassSVM(nu=0.05, gamma="scale").fit_predict(matrix) == -1
    noise = DBSCAN(eps=0.7, min_samples=5).fit_predict(matrix) == -1
    display(pd.DataFrame({"OneClassSVM": svm, "DBSCAN": noise}).sum())
```

## Шаблон генерация признаков и типы

Дополните признаки отношениями, логарифмами и квадратами. Групповые агрегаты и интервалы оценивайте по обучению, для рядов используйте прошлые измерения.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.preprocessing import KBinsDiscretizer, StandardScaler, RobustScaler

if num_cols:
    first = num_cols[0]
    train_extended, test_extended = X_train.copy(), X_test.copy()
    for frame in (train_extended, test_extended):
        frame[f"{first}_square"] = frame[first] ** 2
        frame[f"{first}_signed_log"] = np.sign(frame[first]) * np.log1p(frame[first].abs())
        if len(num_cols) >= 2:
            second = num_cols[1]
            frame["feature_ratio"] = frame[first] / frame[second].replace(0, np.nan)
    # Границы интервалов и параметры масштабирования оцениваются только по train.
    display(train_extended.describe().T)

# Сравните память до и после безопасного изменения типов.
optimized = X_train.copy()
for col in num_cols:
    optimized[col] = pd.to_numeric(optimized[col], downcast="float")
for col in cat_cols:
    optimized[col] = optimized[col].astype("category")
print("Байты:", X_train.memory_usage(deep=True).sum(), optimized.memory_usage(deep=True).sum())
```

**Интервалы, групповые агрегаты и последовательности.**

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted

from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)

from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler
from sklearn.impute import SimpleImputer

AGG_COL = None  # Категориальная группа для агрегирования
TIME_COL = None  # Временная метка, если имеется
TIME_GROUP_COL = None  # Идентификатор последовательности

if num_cols:
    field = num_cols[0]
    train_extended, test_extended = X_train.copy(), X_test.copy()
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    values = imputer.fit_transform(X_train[[field]])
    intervals = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy="quantile")
    intervals.fit(values)
    for frame in (train_extended, test_extended):
        frame["interval"] = intervals.transform(imputer.transform(frame[[field]])).ravel()
    if AGG_COL is not None:
        means = X_train.groupby(AGG_COL, observed=True)[field].mean()
        for frame in (train_extended, test_extended):
            frame["group_mean"] = frame[AGG_COL].map(means).fillna(X_train[field].median())
    # Лаги вычисляем внутри последовательности, в порядке времени.
    if TIME_COL is not None:
        for frame in (train_extended, test_extended):
            ordered = frame.sort_values(TIME_COL)
            if TIME_GROUP_COL is not None:
                lag = ordered.groupby(TIME_GROUP_COL, observed=True)[field].shift()
            else:
                lag = ordered[field].shift()
            frame["lag_1"] = lag
            frame["delta_1"] = frame[field] - frame["lag_1"]
    scale = MinMaxScaler().fit(values)
    print("Диапазон после MinMax:", scale.transform(values).min(),
          scale.transform(values).max())
    display(train_extended.head())
```

## Шаблон корреляции и VIF

Корреляции характеризуют связи, VIF помогает обнаружить мультиколлинеарность.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

numeric = X_train[num_cols].dropna(axis=1, how="all")
if numeric.shape[1] >= 2:
    for method in ("pearson", "spearman", "kendall"):
        corr = numeric.corr(method=method)
        plt.figure(figsize=(7, 5))
        sns.heatmap(corr, cmap="vlag", center=0, annot=len(corr) <= 10)
        plt.title(method)
        plt.show()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        pairs = upper.stack().rename("correlation").to_frame()
        display(pairs.loc[pairs.correlation.abs().nlargest(10).index])
    matrix = SimpleImputer(strategy="median").fit_transform(numeric)
    vif_rows = []
    for i, col in enumerate(numeric.columns):
        predictors = np.delete(matrix, i, axis=1)
        r2 = LinearRegression().fit(predictors, matrix[:, i]).score(predictors, matrix[:, i])
        vif_rows.append({"feature": col, "VIF": np.inf if r2 >= 0.999999 else 1/(1-r2)})
    display(pd.DataFrame(vif_rows))
```

## Шаблон связь признаков с целью

Сравните статистические тесты, взаимную информацию и важность по лесу. Перестановочную важность итоговой модели оценивайте на валидации.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)


import matplotlib.pyplot as plt
from scipy.stats import kruskal
from sklearn.feature_selection import (
    f_classif, f_regression, mutual_info_classif, mutual_info_regression
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance

matrix = preprocessor.fit_transform(X_train)
names = preprocessor.get_feature_names_out()
if TASK == "classification":
    scores, pvalues = f_classif(matrix, y_train)
    mutual = mutual_info_classif(matrix, y_train, random_state=SEED)
    forest = RandomForestClassifier(n_estimators=100, random_state=SEED)
    for col in num_cols:
        samples = [X_train.loc[y_train == label, col].dropna() for label in y_train.unique()]
        samples = [sample for sample in samples if len(sample)]
        if len(samples) >= 2 and pd.concat(samples).nunique() > 1:
            print(col, "Краскел–Уоллис p =", round(kruskal(*samples).pvalue, 4))
else:
    scores, pvalues = f_regression(matrix, y_train)
    mutual = mutual_info_regression(matrix, y_train, random_state=SEED)
    forest = RandomForestRegressor(n_estimators=100, random_state=SEED)

forest.fit(matrix, y_train)
permutation = permutation_importance(forest, matrix, y_train, n_repeats=5,
                                     random_state=SEED)
importance = pd.DataFrame({"feature": names, "F": scores, "p": pvalues,
                           "mutual_information": mutual, "forest": forest.feature_importances_,
                           "permutation": permutation.importances_mean})
display(importance.nlargest(10, "mutual_information"))
for metric in ("F", "mutual_information", "forest", "permutation"):
    importance.nlargest(10, metric).set_index("feature")[metric].sort_values().plot.barh()
    plt.title(metric)
    plt.tight_layout()
    plt.show()
```

## Шаблон обучение подбор и тестовая оценка

Сравните базовую модель, линейные методы и ансамбли. Все преобразования внутри Pipeline переобучаются на каждом сгибе.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)


from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold

N_FOLDS = 3
if TASK == "classification":
    candidates = {
        "Dummy": (DummyClassifier(), {"strategy": ["most_frequent", "prior"]}),
        "Logistic": (LogisticRegression(max_iter=1500), {"C": [0.1, 1, 10]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 9]}),
        "Random forest": (RandomForestClassifier(random_state=SEED, n_estimators=80),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingClassifier(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "f1_macro"
    folds = min(N_FOLDS, int(y_train.value_counts().min()))
    if groups_train is None and folds < 2:
        raise ValueError("Для стратификации нужно минимум два объекта каждого класса")
    if groups_train is None:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
else:
    candidates = {
        "Dummy": (DummyRegressor(), {"strategy": ["mean", "median"]}),
        "Linear": (LinearRegression(), {"fit_intercept": [True, False]}),
        "Ridge": (Ridge(), {"alpha": [0.1, 1, 10]}),
        "Lasso": (Lasso(max_iter=3000), {"alpha": [0.01, 0.1, 1]}),
        "ElasticNet": (ElasticNet(max_iter=3000), {"alpha": [0.01, 0.1],
                                                   "l1_ratio": [0.2, 0.8]}),
        "Random forest": (RandomForestRegressor(n_estimators=80, random_state=SEED),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingRegressor(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "neg_mean_absolute_error"
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(N_FOLDS, groups_train.nunique()))

if TASK == "classification" and "KNN" in candidates:
    min_fold_size = min(len(train) for train, _ in cv.split(X_train, y_train, groups_train))
    candidates["KNN"][1]["n_neighbors"] = [k for k in (3, 5, 9) if k <= min_fold_size] or [1]

searches, rows = {}, []
for name, (estimator, params) in candidates.items():
    pipe = Pipeline([("prepare", preprocessor), ("model", estimator)])
    grid = {f"model__{key}": values for key, values in params.items()}
    search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=1,
                          return_train_score=True, error_score="raise")
    search.fit(X_train, y_train, groups=groups_train)
    searches[name] = search
    rows.append({"model": name, "CV": search.best_score_, "params": search.best_params_,
                 "train_CV": search.cv_results_["mean_train_score"][search.best_index_]})
cv_results = pd.DataFrame(rows).sort_values("CV").iloc[::-1]
display(cv_results)
best_name = cv_results.iloc[0]["model"]
best_model = searches[best_name].best_estimator_
print("Выбор по CV:", best_name)

import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             classification_report, ConfusionMatrixDisplay, roc_curve, auc)
from sklearn.preprocessing import label_binarize, LabelEncoder

rows = []
for name, search in searches.items():
    pred = search.predict(X_test)
    rows.append({"model": name, "accuracy": accuracy_score(y_test, pred),
                 "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                 "F1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
                 "F1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0)})
display(pd.DataFrame(rows))
pred = best_model.predict(X_test)
weights = y_test.map(1 / y_train.value_counts(normalize=True)).fillna(1)
print("Weighted accuracy:", accuracy_score(y_test, pred, sample_weight=weights))
print("Train F1:", f1_score(y_train, best_model.predict(X_train), average="macro"))
print(classification_report(y_test, pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, pred, xticks_rotation=45, cmap="Blues")
plt.tight_layout()
plt.show()

classes = best_model.classes_
probabilities = best_model.predict_proba(X_test)
binary = np.column_stack([np.asarray(y_test == label, dtype=int) for label in classes])
fig, ax = plt.subplots(figsize=(7, 5))
curves = []
for i, label in enumerate(classes):
    if np.unique(binary[:, i]).size == 2:
        fpr, tpr, _ = roc_curve(binary[:, i], probabilities[:, i])
        curves.append((fpr, tpr))
        ax.plot(fpr, tpr, label=f"{label}: {auc(fpr, tpr):.3f}")
if curves:
    fpr, tpr, _ = roc_curve(binary.ravel(), probabilities.ravel())
    ax.plot(fpr, tpr, label=f"micro: {auc(fpr, tpr):.3f}", linestyle=":")
    grid = np.linspace(0, 1, 500)
    mean_tpr = np.mean([np.interp(grid, x, y) for x, y in curves], axis=0)
    ax.plot(grid, mean_tpr, label=f"macro: {auc(grid, mean_tpr):.3f}", linestyle="--")
ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC OvR")
ax.legend()
plt.show()
```

## Шаблон Optuna

Альтернативный поиск параметров по перекрёстной проверке.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)


from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold

N_FOLDS = 3
if TASK == "classification":
    candidates = {
        "Dummy": (DummyClassifier(), {"strategy": ["most_frequent", "prior"]}),
        "Logistic": (LogisticRegression(max_iter=1500), {"C": [0.1, 1, 10]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 9]}),
        "Random forest": (RandomForestClassifier(random_state=SEED, n_estimators=80),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingClassifier(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "f1_macro"
    folds = min(N_FOLDS, int(y_train.value_counts().min()))
    if groups_train is None and folds < 2:
        raise ValueError("Для стратификации нужно минимум два объекта каждого класса")
    if groups_train is None:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
else:
    candidates = {
        "Dummy": (DummyRegressor(), {"strategy": ["mean", "median"]}),
        "Linear": (LinearRegression(), {"fit_intercept": [True, False]}),
        "Ridge": (Ridge(), {"alpha": [0.1, 1, 10]}),
        "Lasso": (Lasso(max_iter=3000), {"alpha": [0.01, 0.1, 1]}),
        "ElasticNet": (ElasticNet(max_iter=3000), {"alpha": [0.01, 0.1],
                                                   "l1_ratio": [0.2, 0.8]}),
        "Random forest": (RandomForestRegressor(n_estimators=80, random_state=SEED),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingRegressor(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "neg_mean_absolute_error"
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(N_FOLDS, groups_train.nunique()))

if TASK == "classification" and "KNN" in candidates:
    min_fold_size = min(len(train) for train, _ in cv.split(X_train, y_train, groups_train))
    candidates["KNN"][1]["n_neighbors"] = [k for k in (3, 5, 9) if k <= min_fold_size] or [1]

searches, rows = {}, []
for name, (estimator, params) in candidates.items():
    pipe = Pipeline([("prepare", preprocessor), ("model", estimator)])
    grid = {f"model__{key}": values for key, values in params.items()}
    search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=1,
                          return_train_score=True, error_score="raise")
    search.fit(X_train, y_train, groups=groups_train)
    searches[name] = search
    rows.append({"model": name, "CV": search.best_score_, "params": search.best_params_,
                 "train_CV": search.cv_results_["mean_train_score"][search.best_index_]})
cv_results = pd.DataFrame(rows).sort_values("CV").iloc[::-1]
display(cv_results)
best_name = cv_results.iloc[0]["model"]
best_model = searches[best_name].best_estimator_
print("Выбор по CV:", best_name)

import optuna
from sklearn.model_selection import cross_val_score

N_TRIALS = 12
optuna.logging.set_verbosity(optuna.logging.WARNING)
optuna_results = []
for name, (estimator, params) in candidates.items():
    def objective(trial):
        trial_params = {f"model__{key}": trial.suggest_categorical(key, values)
                        for key, values in params.items()}
        pipe = Pipeline([("prepare", preprocessor), ("model", estimator)])
        pipe.set_params(**trial_params)
        return cross_val_score(pipe, X_train, y_train, groups=groups_train,
                               scoring=scoring, cv=cv, error_score="raise").mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS)
    optuna_results.append({"model": name, "CV": study.best_value,
                           "params": study.best_params})
display(pd.DataFrame(optuna_results).sort_values("CV").iloc[::-1])
```

## Шаблон SHAP

Мы объясняем прогноз с помощью пермутационного алгоритма SHAP. Для классификации укажите индекс интересующего класса.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)


from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold

N_FOLDS = 3
if TASK == "classification":
    candidates = {
        "Dummy": (DummyClassifier(), {"strategy": ["most_frequent", "prior"]}),
        "Logistic": (LogisticRegression(max_iter=1500), {"C": [0.1, 1, 10]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 9]}),
        "Random forest": (RandomForestClassifier(random_state=SEED, n_estimators=80),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingClassifier(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "f1_macro"
    folds = min(N_FOLDS, int(y_train.value_counts().min()))
    if groups_train is None and folds < 2:
        raise ValueError("Для стратификации нужно минимум два объекта каждого класса")
    if groups_train is None:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
else:
    candidates = {
        "Dummy": (DummyRegressor(), {"strategy": ["mean", "median"]}),
        "Linear": (LinearRegression(), {"fit_intercept": [True, False]}),
        "Ridge": (Ridge(), {"alpha": [0.1, 1, 10]}),
        "Lasso": (Lasso(max_iter=3000), {"alpha": [0.01, 0.1, 1]}),
        "ElasticNet": (ElasticNet(max_iter=3000), {"alpha": [0.01, 0.1],
                                                   "l1_ratio": [0.2, 0.8]}),
        "Random forest": (RandomForestRegressor(n_estimators=80, random_state=SEED),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingRegressor(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "neg_mean_absolute_error"
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(N_FOLDS, groups_train.nunique()))

if TASK == "classification" and "KNN" in candidates:
    min_fold_size = min(len(train) for train, _ in cv.split(X_train, y_train, groups_train))
    candidates["KNN"][1]["n_neighbors"] = [k for k in (3, 5, 9) if k <= min_fold_size] or [1]

searches, rows = {}, []
for name, (estimator, params) in candidates.items():
    pipe = Pipeline([("prepare", preprocessor), ("model", estimator)])
    grid = {f"model__{key}": values for key, values in params.items()}
    search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=1,
                          return_train_score=True, error_score="raise")
    search.fit(X_train, y_train, groups=groups_train)
    searches[name] = search
    rows.append({"model": name, "CV": search.best_score_, "params": search.best_params_,
                 "train_CV": search.cv_results_["mean_train_score"][search.best_index_]})
cv_results = pd.DataFrame(rows).sort_values("CV").iloc[::-1]
display(cv_results)
best_name = cv_results.iloc[0]["model"]
best_model = searches[best_name].best_estimator_
print("Выбор по CV:", best_name)

import shap
import matplotlib.pyplot as plt

SHAP_ROWS = 30
prepared = best_model.named_steps["prepare"]
estimator = best_model.named_steps["model"]
names = prepared.get_feature_names_out()
background = prepared.transform(
    X_train.sample(min(SHAP_ROWS, len(X_train)), random_state=SEED)
)
sample = prepared.transform(X_test.iloc[:SHAP_ROWS])
if TASK == "classification":
    # Объясняем вероятность выбранного класса; порядок определяется classes_.
    class_index = 0
    predict = lambda values: estimator.predict_proba(values)[:, class_index]
else:
    predict = estimator.predict
explainer = shap.Explainer(
    predict, background, feature_names=list(names), algorithm="permutation"
)
shap_values = explainer(sample, max_evals=max(2 * len(names) + 1, 100))
shap.plots.beeswarm(shap_values, max_display=min(12, len(names)), show=False)
plt.tight_layout()
plt.show()
```

## Шаблон сохранение модели

Сохраняем единый обучаемый пайплайн, схему входных признаков и классы. Повторно загружаем и проверяем прогноз.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)


from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, StratifiedKFold

N_FOLDS = 3
if TASK == "classification":
    candidates = {
        "Dummy": (DummyClassifier(), {"strategy": ["most_frequent", "prior"]}),
        "Logistic": (LogisticRegression(max_iter=1500), {"C": [0.1, 1, 10]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 9]}),
        "Random forest": (RandomForestClassifier(random_state=SEED, n_estimators=80),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingClassifier(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingClassifier(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "f1_macro"
    folds = min(N_FOLDS, int(y_train.value_counts().min()))
    if groups_train is None and folds < 2:
        raise ValueError("Для стратификации нужно минимум два объекта каждого класса")
    if groups_train is None:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
else:
    candidates = {
        "Dummy": (DummyRegressor(), {"strategy": ["mean", "median"]}),
        "Linear": (LinearRegression(), {"fit_intercept": [True, False]}),
        "Ridge": (Ridge(), {"alpha": [0.1, 1, 10]}),
        "Lasso": (Lasso(max_iter=3000), {"alpha": [0.01, 0.1, 1]}),
        "ElasticNet": (ElasticNet(max_iter=3000), {"alpha": [0.01, 0.1],
                                                   "l1_ratio": [0.2, 0.8]}),
        "Random forest": (RandomForestRegressor(n_estimators=80, random_state=SEED),
                          {"max_depth": [3, 8, None]}),
        "Gradient boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"n_estimators": [40, 80], "max_depth": [2, 3]}),
        "Hist gradient boosting": (HistGradientBoostingRegressor(random_state=SEED),
                                   {"max_leaf_nodes": [7, 15]}),
    }
    scoring = "neg_mean_absolute_error"
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(N_FOLDS, groups_train.nunique()))

if TASK == "classification" and "KNN" in candidates:
    min_fold_size = min(len(train) for train, _ in cv.split(X_train, y_train, groups_train))
    candidates["KNN"][1]["n_neighbors"] = [k for k in (3, 5, 9) if k <= min_fold_size] or [1]

searches, rows = {}, []
for name, (estimator, params) in candidates.items():
    pipe = Pipeline([("prepare", preprocessor), ("model", estimator)])
    grid = {f"model__{key}": values for key, values in params.items()}
    search = GridSearchCV(pipe, grid, scoring=scoring, cv=cv, n_jobs=1,
                          return_train_score=True, error_score="raise")
    search.fit(X_train, y_train, groups=groups_train)
    searches[name] = search
    rows.append({"model": name, "CV": search.best_score_, "params": search.best_params_,
                 "train_CV": search.cv_results_["mean_train_score"][search.best_index_]})
cv_results = pd.DataFrame(rows).sort_values("CV").iloc[::-1]
display(cv_results)
best_name = cv_results.iloc[0]["model"]
best_model = searches[best_name].best_estimator_
print("Выбор по CV:", best_name)

from pathlib import Path
import joblib
import pickle

MODEL_PATH = Path("model.joblib")
artifact = {"pipeline": best_model, "feature_columns": list(X_train.columns),
            "missing_markers": MISSING_MARKERS,
            "numeric_columns": num_cols,
            "classes": list(getattr(best_model, "classes_", [])), "task": TASK,
            "training_rows": len(X_train), "target_column": TARGET_COL}
joblib.dump(artifact, MODEL_PATH)
with open("model.pkl", "wb") as file:
    pickle.dump(artifact, file)
loaded = joblib.load(MODEL_PATH)
demo = X_test.iloc[:5][loaded["feature_columns"]]
assert np.array_equal(loaded["pipeline"].predict(demo), best_model.predict(demo))
print("Проверка загрузки пройдена:", loaded["pipeline"].predict(demo))
```

## Дополнительные модели и ансамбли

Сравнение моделей на одинаковых сгибах, включая SVM, деревья, бэггинг, стэкинг и MLP.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from sklearn.base import clone
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, GroupKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier, AdaBoostClassifier,
    StackingClassifier, ExtraTreesClassifier, BaggingRegressor, RandomForestRegressor,
    AdaBoostRegressor, StackingRegressor, ExtraTreesRegressor)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    BayesianRidge,
    HuberRegressor,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import PolynomialFeatures

if TASK == "classification":
    models = {
        "GaussianNB": GaussianNB(), "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM linear": SVC(kernel="linear"), "SVM poly": SVC(kernel="poly"),
        "SVM RBF": SVC(kernel="rbf"), "SVM sigmoid": SVC(kernel="sigmoid"),
        "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Bagging": BaggingClassifier(n_estimators=30, random_state=SEED),
        "Extra trees": ExtraTreesClassifier(n_estimators=50, random_state=SEED),
        "AdaBoost": AdaBoostClassifier(n_estimators=30, random_state=SEED),
        "Stacking": StackingClassifier([("lr", LogisticRegression(max_iter=1000)),
            ("rf", RandomForestClassifier(n_estimators=30, random_state=SEED))], cv=2),
        "MLP": MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=SEED),
    }
    scorer = "f1_macro"
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
else:
    models = {
        "Polynomial": Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)),
                                ("ridge", Ridge(alpha=1))]),
        "Bayesian ridge": BayesianRidge(), "Huber": HuberRegressor(max_iter=500),
        "KNN": KNeighborsRegressor(n_neighbors=5), "SVR": SVR(kernel="rbf"),
        "Decision tree": DecisionTreeRegressor(max_depth=5, random_state=SEED),
        "Bagging": BaggingRegressor(n_estimators=30, random_state=SEED),
        "Extra trees": ExtraTreesRegressor(n_estimators=50, random_state=SEED),
        "AdaBoost": AdaBoostRegressor(n_estimators=30, random_state=SEED),
        "Stacking": StackingRegressor([("lr", LinearRegression()),
            ("rf", RandomForestRegressor(n_estimators=30, random_state=SEED))], cv=2),
        "MLP": MLPRegressor(hidden_layer_sizes=(32,), max_iter=300, random_state=SEED),
    }
    scorer = "neg_mean_absolute_error"
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(3, groups_train.nunique()))
    models.pop("Stacking")  # Внутренние сгибы Stacking должны тоже учитывать группы.

results = []
for name, estimator in models.items():
    pipe = Pipeline([("prepare", clone(preprocessor)), ("model", estimator)])
    scores = cross_val_score(pipe, X_train, y_train, groups=groups_train, cv=cv,
                             scoring=scorer, error_score="raise")
    results.append({"model": name, "CV mean": scores.mean(), "CV std": scores.std()})
display(pd.DataFrame(results).sort_values("CV mean").iloc[::-1])
```

## CatBoost XGBoost и LightGBM

Установите соответствующие библиотеки для этого самостоятельного блока.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, GroupKFold
from sklearn.preprocessing import LabelEncoder
from catboost import CatBoostClassifier, CatBoostRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

if TASK == "classification":
    target_encoder = LabelEncoder().fit(y_train)
    y_model = target_encoder.transform(y_train)
    models = {"CatBoost": CatBoostClassifier(iterations=100, verbose=False, random_seed=SEED),
              "XGBoost": XGBClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
              "LightGBM": LGBMClassifier(n_estimators=100, verbosity=-1, random_state=SEED)}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scorer = "f1_macro"
else:
    y_model = y_train
    models = {"CatBoost": CatBoostRegressor(iterations=100, verbose=False, random_seed=SEED),
              "XGBoost": XGBRegressor(n_estimators=100, random_state=SEED, n_jobs=1),
              "LightGBM": LGBMRegressor(n_estimators=100, verbosity=-1, random_state=SEED)}
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    scorer = "neg_mean_absolute_error"
if groups_train is not None:
    cv = GroupKFold(n_splits=min(3, groups_train.nunique()))
for name, model in models.items():
    pipe = Pipeline([("prepare", preprocessor), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_model, groups=groups_train, cv=cv,
        scoring=scorer)
    print(name, scores.mean(), scores.std())
```

## Отбор и проекции признаков

Отбор признаков выполняется внутри сгибов. t-SNE и другие проекции здесь служат для разведочного анализа.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    f_regression,
    RFE,
)
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE, Isomap
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold, GroupKFold
import matplotlib.pyplot as plt

matrix = preprocessor.fit_transform(X_train)
k = min(5, matrix.shape[1])
if TASK == "classification":
    score_func, estimator = f_classif, LogisticRegression(max_iter=1000)
    scoring = "f1_macro"
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
else:
    score_func, estimator = f_regression, Ridge()
    scoring = "neg_mean_absolute_error"
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(3, groups_train.nunique()))
methods = {"variance": VarianceThreshold(threshold=0),
           "SelectKBest": SelectKBest(score_func=score_func, k=k),
           "RFE": RFE(estimator, n_features_to_select=k),
           "PCA": PCA(n_components=min(2, matrix.shape[1]))}
for name, method in methods.items():
    pipe = Pipeline([("prepare", preprocessor), ("reduce", method), ("model", estimator)])
    print(name, cross_val_score(pipe, X_train, y_train, groups=groups_train,
                                cv=cv, scoring=scoring).mean())

# Проекции для диагностики, не используем их в отложенном тесте.
matrix = matrix[:2000]
colors = (pd.factorize(y_train.iloc[:len(matrix)])[0]
          if TASK == "classification" else y_train.iloc[:len(matrix)])
views = {"Kernel PCA (RBF)": KernelPCA(n_components=2, kernel="rbf"),
         "Kernel PCA (poly)": KernelPCA(n_components=2, kernel="poly"),
         "Kernel PCA (sigmoid)": KernelPCA(n_components=2, kernel="sigmoid"),
         "t-SNE": TSNE(n_components=2, perplexity=min(30, len(matrix)-1), random_state=SEED),
         "Isomap": Isomap(n_components=2, n_neighbors=min(5, len(matrix)-1))}
try:
    from umap import UMAP
    views["UMAP"] = UMAP(n_components=2, random_state=SEED)
except ImportError:
    print("Для UMAP установите umap-learn")
for name, method in views.items():
    points = method.fit_transform(matrix)
    plt.scatter(points[:, 0], points[:, 1], c=colors, s=8)
    plt.title(name)
    plt.show()
```

## Собственные алгоритмы и метрики

Простая реализация ближайших соседей, метрик и PCA помогает проверить смысл библиотечных методов.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.svm import SVC
from sklearn.linear_model import Ridge

matrix_train = preprocessor.fit_transform(X_train)
matrix_test = preprocessor.transform(X_test)
if TASK == "classification":
    K = min(5, len(matrix_train))
    distances = euclidean_distances(matrix_test, matrix_train)
    indices = np.argsort(distances, axis=1)[:, :K]
    predictions = [pd.Series(y_train.iloc[row]).value_counts().idxmax() for row in indices]
    reference = KNeighborsClassifier(n_neighbors=K).fit(matrix_train, y_train)
    print("Совпадение со sklearn:", np.mean(reference.predict(matrix_test) == predictions))
    cm = confusion_matrix(y_test, predictions)
    tp = np.diag(cm)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(len(tp)), where=cm.sum(axis=0)>0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(len(tp)), where=cm.sum(axis=1)>0)
    f1 = np.divide(2*precision*recall, precision+recall,
                   out=np.zeros(len(tp)), where=precision+recall>0)
    print("Accuracy:", tp.sum()/cm.sum(), "Macro F1:", f1.mean())
    def exponential_kernel(a, b):
        return np.exp(-0.5*euclidean_distances(a,b))
    svm = SVC(kernel=exponential_kernel).fit(matrix_train, y_train)
    print("SVM exponential:", svm.score(matrix_test, y_test))
else:
    prediction = Ridge().fit(matrix_train, y_train).predict(matrix_test)
    error = y_test.to_numpy()-prediction
    mse = np.mean(error**2)
    mae = np.mean(np.abs(error))
    total = np.sum((y_test-y_test.mean())**2)
    r2 = 1-np.sum(error**2)/total if total>0 else np.nan
    print("Собственные метрики:", mae, mse, np.sqrt(mse), r2)
    print("sklearn:", mean_absolute_error(y_test,prediction),
          mean_squared_error(y_test,prediction), r2_score(y_test,prediction))

# PCA через собственные векторы ковариационной матрицы.
centered = matrix_train - matrix_train.mean(axis=0)
covariance = centered.T @ centered / max(1, len(centered)-1)
values, vectors = np.linalg.eigh(covariance)
projection = centered @ vectors[:, np.argsort(values)[::-1][:2]]
print("Проекция PCA:", projection.shape)
```

## Полносвязная сеть Keras

Сравнение Adam, SGD и RMSprop по валидационной функции потерь. Для запуска нужен TensorFlow. Сохранена только модель сети, для применения также требуется тот же преобразователь признаков.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, f1_score

tf.keras.utils.set_random_seed(SEED)
if groups_train is None:
    xa, xv, ya, yv = train_test_split(X_train, y_train, test_size=0.25,
                                      random_state=SEED,
                                      stratify=y_train if TASK=="classification" else None)
else:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    a, v = next(splitter.split(X_train, y_train, groups_train))
    xa, xv, ya, yv = X_train.iloc[a], X_train.iloc[v], y_train.iloc[a], y_train.iloc[v]
ma = preprocessor.fit_transform(xa)
mv = preprocessor.transform(xv)
mt = preprocessor.transform(X_test)
if TASK == "classification":
    labeler = LabelEncoder().fit(ya)
    ya, yv = labeler.transform(ya), labeler.transform(yv)
    units, activation, loss = (
        len(labeler.classes_), "softmax", "sparse_categorical_crossentropy"
    )
else:
    units, activation, loss = 1, "linear", "mse"
histories, models = {}, {}
for name in ("adam", "sgd", "rmsprop"):
    model = keras.Sequential([keras.Input(shape=(ma.shape[1],)),
        keras.layers.Dense(32, activation="relu"), keras.layers.Dropout(0.1),
        keras.layers.Dense(units, activation=activation)])
    model.compile(optimizer=name, loss=loss)
    history = model.fit(ma, ya, validation_data=(mv,yv), epochs=30, verbose=0,
                        callbacks=[keras.callbacks.EarlyStopping(patience=5,
                            restore_best_weights=True)])
    models[name], histories[name] = model, history.history
best = min(histories, key=lambda name:min(histories[name]["val_loss"]))
pred = models[best].predict(mt, verbose=0)
if TASK == "classification":
    print(best, f1_score(y_test, labeler.inverse_transform(pred.argmax(axis=1)),
        average="macro"))
else:
    print(best, mean_absolute_error(y_test, pred.ravel()))
models[best].save("network.keras")
```

## Автоматическое сравнение PyCaret

Автоматический лидерборд моделей. Для запуска требуется отдельная совместимая среда PyCaret.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from sklearn.model_selection import GroupKFold

training = X_train.copy()
training[TARGET_COL] = y_train
if groups_train is not None:
    raise ValueError("Для групповых данных задайте групповую схему PyCaret отдельно")
if TASK == "classification":
    from pycaret.classification import ClassificationExperiment
    experiment = ClassificationExperiment()
    experiment.setup(training, target=TARGET_COL, session_id=SEED, fold=3, verbose=False)
    best = experiment.compare_models(sort="F1", include=["lr","dt","rf","ada","gbc"])
else:
    from pycaret.regression import RegressionExperiment
    experiment = RegressionExperiment()
    experiment.setup(training, target=TARGET_COL, session_id=SEED, fold=3, verbose=False)
    best = experiment.compare_models(sort="MAE", include=["lr","dt","rf","ada","gbr"])
display(experiment.pull())
display(experiment.predict_model(best, data=X_test.copy()).head())
```

## Дисбаланс классов и порог решения

SMOTE, случайное увеличение и уменьшение выборки применяются только внутри обучающих сгибов. Для исходных категорий предпочтителен SMOTENC. Порог выбирается на отдельной валидации.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from imblearn.pipeline import Pipeline as ResamplingPipeline
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_validate
from sklearn.metrics import (average_precision_score, precision_recall_curve, roc_auc_score,
                             f1_score, classification_report, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt

if y_train.nunique() != 2:
    raise ValueError("Для примера выбора порога требуется бинарная цель")
POSITIVE_LABEL = y_train.value_counts().index[-1]
negative_label = next(label for label in y_train.unique() if label != POSITIVE_LABEL)
y_binary = (y_train == POSITIVE_LABEL).astype(int)
folds = min(3, int(y_binary.value_counts().min()))
cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(3, groups_train.nunique()))
samplers = {"none": "passthrough", "under": RandomUnderSampler(random_state=SEED),
            "over": RandomOverSampler(random_state=SEED),
            "smote": SMOTE(random_state=SEED, k_neighbors=2)}
rows = []
for name, sampler in samplers.items():
    model = ResamplingPipeline([("prepare", preprocessor), ("sample", sampler),
                                ("model", LogisticRegression(max_iter=1000))])
    scores = cross_validate(model, X_train, y_binary, groups=groups_train, cv=cv,
                            scoring=["average_precision", "roc_auc", "f1"])
    rows.append({"sampling": name, **{m: scores["test_"+m].mean()
                 for m in ("average_precision", "roc_auc", "f1")}})
display(pd.DataFrame(rows))

# Отдельная валидация для выбора порога, тест сохраняем до конца.
if groups_train is None:
    xa, xv, ya, yv = train_test_split(X_train, y_binary, test_size=0.25,
                                      stratify=y_binary, random_state=SEED)
else:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    a, v = next(splitter.split(X_train, y_binary, groups_train))
    xa, xv, ya, yv = X_train.iloc[a], X_train.iloc[v], y_binary.iloc[a], y_binary.iloc[v]
weighted = Pipeline([("prepare", preprocessor), ("model", LogisticRegression(
    class_weight="balanced", max_iter=1000))])
weighted.fit(xa, ya)
proba_val = weighted.predict_proba(xv)[:, 1]
thresholds = np.linspace(0.05, 0.95, 91)
threshold = max(thresholds, key=lambda t: f1_score(yv, proba_val >= t, zero_division=0))
proba = weighted.predict_proba(X_test)[:, 1]
actual = (y_test == POSITIVE_LABEL).astype(int)
pred = (proba >= threshold).astype(int)
print("Threshold:", threshold, "PR-AUC (AP):", average_precision_score(actual, proba))
print("ROC-AUC:", roc_auc_score(actual, proba))
print(classification_report(actual, pred, target_names=[str(negative_label),
    str(POSITIVE_LABEL)]))
precision, recall, _ = precision_recall_curve(actual, proba)
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()
ConfusionMatrixDisplay.from_predictions(actual, pred)
plt.show()
```

## Кластеризация

Обучение кластеров на признаках. ARI и AMI сравнивают группы с известными метками.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, AffinityPropagation
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             adjusted_rand_score, adjusted_mutual_info_score)
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

N_CLUSTERS = 3
matrix = preprocessor.fit_transform(X_train)[:2000]
methods = {"KMeans": KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=SEED),
           "Hierarchical": AgglomerativeClustering(n_clusters=N_CLUSTERS),
           "DBSCAN": DBSCAN(eps=0.5, min_samples=5),
           "EM": GaussianMixture(n_components=N_CLUSTERS, random_state=SEED),
           "Affinity": AffinityPropagation(random_state=SEED)}
points = PCA(n_components=2).fit_transform(matrix)
rows = []
for name, model in methods.items():
    labels = model.fit_predict(matrix)
    mask = labels != -1
    if 1 < len(set(labels[mask])) < mask.sum():
        rows.append({"method": name, "silhouette": silhouette_score(matrix[mask],
            labels[mask]),
                     "CH": calinski_harabasz_score(matrix[mask], labels[mask]),
                     "ARI": adjusted_rand_score(y_train.iloc[:len(matrix)][mask],
                         labels[mask]),
                     "AMI": adjusted_mutual_info_score(y_train.iloc[:len(matrix)][mask],
                         labels[mask])})
    plt.scatter(points[:, 0], points[:, 1], c=labels, s=8)
    plt.title(name)
    plt.show()
display(pd.DataFrame(rows))
```

## Альтернативный поиск гиперпараметров

Hyperopt, Ray Tune и Keras Tuner. Установите библиотеку выбранного метода. Для первых двух используется единая перекрёстная проверка, для Keras Tuner — отдельная внутренняя валидация.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/features.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
DROP_CLASSES = []
NUM_COLS = None  # Если нужно, задайте числовые поля явно
CAT_COLS = []  # Поля, которые необходимо считать категориями
MISSING_MARKERS = ["----", "-", "?"]

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="many_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(MISSING_MARKERS, np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

# После удаления мусорных маркеров восстанавливаем числовые типы.
for col in feature_cols:
    if col in CAT_COLS:
        df[col] = df[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        continue
    if NUM_COLS is not None and col not in NUM_COLS:
        continue
    converted = pd.to_numeric(df[col], errors="coerce")
    if NUM_COLS is not None or converted.notna().sum() == df[col].notna().sum():
        df[col] = converted


from sklearn.model_selection import train_test_split, GroupShuffleSplit

TASK = "classification"
SPLIT_MODE = "stratified"  # random, stratified, group
TEST_SIZE = 0.2
SEED = 42

X = df[feature_cols].copy()
y = df[TARGET_COL].copy()
if TASK == "regression":
    y = pd.to_numeric(y, errors="raise")

if SPLIT_MODE == "group":
    groups = df[GROUP_COL]
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    assert set(groups_train).isdisjoint(groups.iloc[test_idx])
else:
    stratify = y if SPLIT_MODE == "stratified" and TASK == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=stratify
    )
    groups_train = None

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train if c not in num_cols]
print("Обучение:", X_train.shape, "Тест:", X_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, RobustScaler

IMPUTER = "median"  # mean, median, knn, mice
SCALER = "standard"  # standard, robust
ENCODER = "onehot"  # onehot, ordinal
CAT_FILL = "constant"  # constant, most_frequent

imputers = {
    "mean": SimpleImputer(strategy="mean", keep_empty_features=True),
    "median": SimpleImputer(strategy="median", keep_empty_features=True),
    "knn": KNNImputer(n_neighbors=5, keep_empty_features=True),
    "mice": IterativeImputer(random_state=SEED, keep_empty_features=True),
}
scalers = {"standard": StandardScaler(), "robust": RobustScaler()}
encoders = {
    "onehot": OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}
numeric_pipe = Pipeline([
    ("scale", scalers[SCALER]),
    ("impute", imputers[IMPUTER]),
])
category_pipe = Pipeline([
    ("impute", SimpleImputer(
        strategy=CAT_FILL, fill_value="missing", keep_empty_features=True
    )),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)




from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold, GroupKFold

SEARCH = "hyperopt"  # hyperopt, ray, keras_tuner
N_TRIALS = 6
if TASK == "classification":
    model_type = MLPClassifier
    scoring = "f1_macro"
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
else:
    model_type = MLPRegressor
    scoring = "neg_mean_absolute_error"
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
if groups_train is not None:
    cv = GroupKFold(n_splits=min(3, groups_train.nunique()))

def evaluate(units, rate):
    model = model_type(hidden_layer_sizes=(int(units),), learning_rate_init=rate,
                       max_iter=200, random_state=SEED)
    pipe = Pipeline([("prepare", preprocessor), ("model", model)])
    return cross_val_score(pipe, X_train, y_train, groups=groups_train,
                           cv=cv, scoring=scoring).mean()

if SEARCH == "hyperopt":
    from hyperopt import fmin, tpe, hp, STATUS_OK
    space = {"units": hp.quniform("units", 16, 64, 8),
             "rate": hp.loguniform("rate", np.log(0.0001), np.log(0.01))}
    result = fmin(lambda p: {"loss": -evaluate(p["units"], p["rate"]), "status": STATUS_OK},
                  space=space, algo=tpe.suggest, max_evals=N_TRIALS,
                  rstate=np.random.default_rng(SEED))
    print(result)
elif SEARCH == "ray":
    from ray import tune
    def objective(config):
        tune.report({"score": evaluate(config["units"], config["rate"])})
    tuner = tune.Tuner(objective, param_space={"units": tune.choice([16,32,64]),
                       "rate": tune.loguniform(0.0001,0.01)},
                       tune_config=tune.TuneConfig(num_samples=N_TRIALS,
                                                  metric="score", mode="max"))
    print(tuner.fit().get_best_result().config)
elif SEARCH == "keras_tuner":
    import keras_tuner as kt
    from tensorflow import keras
    from sklearn.preprocessing import LabelEncoder
    if groups_train is None:
        a, v = train_test_split(np.arange(len(X_train)), test_size=0.25,
                                random_state=SEED,
                                stratify=y_train if TASK=="classification" else None)
    else:
        gsplit = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
        a, v = next(gsplit.split(X_train, y_train, groups_train))
    xa, xv = X_train.iloc[a], X_train.iloc[v]
    ya, yv = y_train.iloc[a], y_train.iloc[v]
    ma, mv = preprocessor.fit_transform(xa), preprocessor.transform(xv)
    if TASK == "classification":
        encoder = LabelEncoder().fit(ya)
        ya, yv = encoder.transform(ya), encoder.transform(yv)
        units_out, activation = len(encoder.classes_), "softmax"
        loss = "sparse_categorical_crossentropy"
    else:
        units_out, activation, loss = 1, "linear", "mse"
    def build(hp):
        model = keras.Sequential([keras.Input(shape=(ma.shape[1],)),
            keras.layers.Dense(hp.Int("units", 16,64,step=16), activation="relu"),
            keras.layers.Dense(units_out, activation=activation)])
        model.compile(optimizer=keras.optimizers.Adam(hp.Float("rate",1e-4,1e-2,
                      sampling="log")), loss=loss)
        return model
    tuner = kt.RandomSearch(build, objective="val_loss", max_trials=N_TRIALS,
                            directory="tuning_runs", project_name="dense_network",
                            overwrite=True)
    tuner.search(ma, ya, validation_data=(mv,yv), epochs=10, verbose=0)
    print(tuner.get_best_hyperparameters(1)[0].values)
```
