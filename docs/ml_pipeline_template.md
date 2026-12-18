# Сквозной шаблон машинного обучения

Настройте пути и имена полей в выбранной ячейке. Универсальные примеры работают с табличными файлами. Для запуска нужны pandas, numpy, scikit-learn, matplotlib, seaborn и scipy. Дополнительно: optuna, shap, joblib, streamlit, python-pptx.

## Оглавление

- [Загрузка исходных данных и отбор полей](#загрузка-исходных-данных-и-отбор-полей)
- [Проектирование структуры хранения записей](#проектирование-структуры-хранения-записей)
- [Разделение данных на выборки](#разделение-данных-на-выборки)
- [Очистка и предобработка признаков](#очистка-и-предобработка-признаков)
- [Словарь атрибутов и описательные статистики](#словарь-атрибутов-и-описательные-статистики)
- [Фиксация подготовленных данных](#фиксация-подготовленных-данных)
- [Выбор методов анализа взаимосвязей](#выбор-методов-анализа-взаимосвязей)
- [Оценка связей между входными признаками](#оценка-связей-между-входными-признаками)
- [Оценка влияния признаков на цель](#оценка-влияния-признаков-на-цель)
- [Выбор моделей и настройка параметров](#выбор-моделей-и-настройка-параметров)
- [Оценка качества на тестовой выборке](#оценка-качества-на-тестовой-выборке)
- [Сохранение обученной модели](#сохранение-обученной-модели)
- [Упаковка результатов моделирования](#упаковка-результатов-моделирования)
- [Разработка интерактивного приложения](#разработка-интерактивного-приложения)
- [Оформление демонстрационной презентации](#оформление-демонстрационной-презентации)
- [Сводный отчёт и упаковка проекта](#сводный-отчёт-и-упаковка-проекта)
  - [Сводный отчёт](#сводный-отчёт)

## Загрузка исходных данных и отбор полей

Работа начинается с определения источника и смысла записей. Результат загрузки — таблица с выделенными признаками и целью.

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
```

## Проектирование структуры хранения записей

У каждого поля есть ожидаемый тип и назначение. Схема — описание этих требований. Проверка позволяет обнаружить ошибки структуры до анализа.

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

## Разделение данных на выборки

Оценивать модель следует на ранее неизвестных наблюдениях. Разбиение — способ получить такие наблюдения. При наличии групп учитывают их целостность. Для несбалансированных классов полезна стратификация.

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

Обоснование: независимые записи допускают случайное разделение; для неравных классов выбирают стратификацию; повторные измерения одного объекта требуют группового разделения.

## Очистка и предобработка признаков

Качество исходных измерений влияет на весь последующий анализ. Предобработка — последовательность преобразований исходных полей. Сначала выявляют некорректные значения и пропуски. Затем сравнивают способы заполнения и ищут аномалии. Параметры преобразований определяют по обучающим данным.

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

Вывод: укажите пропуски, выбранный метод восстановления, диагностические признаки аномалий и причины сохранения или удаления наблюдений. Для порядковых категорий задайте осмысленный порядок, для номинальных используйте OneHotEncoder. LabelEncoder применяют к цели.

**Дополнительные методы детекции и преобразования цели.**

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

**Дополнительная генерация признаков.**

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

## Словарь атрибутов и описательные статистики

Перед моделированием полезно собрать информацию о каждом поле. Словарь атрибутов — основа согласованного описания данных. Для числовых полей важны диапазон и разброс. Для категориальных полей полезно число уникальных значений. Доля пропусков показывает полноту записей. Статистика помогает выбрать подходы к обработке.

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
```

## Фиксация подготовленных данных

После преобразования таблиц полезно сохранить результаты текущего этапа. Архив — компактный способ передачи подготовленных файлов. Сохраняют обучающую и тестовую таблицы. Для обеих фиксируют порядок признаков. Затем проверяют состав архива. В отчёте описывают применённые преобразования. Отдельно указывают особенности исходных данных.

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


train_prepared = pd.DataFrame(preprocessor.fit_transform(X_train),
                              columns=preprocessor.get_feature_names_out())
test_prepared = pd.DataFrame(preprocessor.transform(X_test),
                             columns=preprocessor.get_feature_names_out())
train_prepared[TARGET_COL] = y_train.to_numpy()
test_prepared[TARGET_COL] = y_test.to_numpy()
train_prepared.to_csv("prepared_train.csv", index=False)
test_prepared.to_csv("prepared_test.csv", index=False)
```

```python
from pathlib import Path
import zipfile

ARCHIVE = Path("data.zip")
FILES = [Path("prepared_train.csv"), Path("prepared_test.csv")]
missing = [str(path) for path in FILES if not path.is_file()]
if missing:
    raise FileNotFoundError(f"Не найдены файлы: {missing}")
with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in FILES:
        archive.write(path, arcname=path.name)
with zipfile.ZipFile(ARCHIVE) as archive:
    assert archive.testzip() is None
    print(archive.namelist())
```

Отчёт: перечислите обработанные поля, способы преобразования, число строк и имена подготовленных таблиц.

## Выбор методов анализа взаимосвязей

Зависимости признаков бывают линейными и монотонными. Отдельно изучают влияние каждого поля на целевую переменную. Набор методов — средство проверить эти свойства с разных сторон.

Пирсон измеряет линейную связь, Спирмен и Кендалл — согласованность рангов. VIF оценивает зависимость поля от набора остальных. ANOVA и Краскел–Уоллис проверяют различия между группами, взаимная информация дополняет их нелинейными зависимостями, важность леса и перестановки оценивают вклад в прогноз.

## Оценка связей между входными признаками

Избыточность признаков способна усложнить модель. Корреляции помогают обнаружить связанные поля. Тепловая карта — удобное представление результатов. Проверка мультиколлинеарности дополняет парные сравнения.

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

Интерпретация: перечислите наиболее связанные пары, знаки связей, высокие VIF и основания для отбора.

## Оценка влияния признаков на цель

Связь с целью определяет потенциальную полезность признаков. Разные статистические методы чувствительны к разным зависимостям. Важность признака — количественная оценка его вклада в прогноз. Ранг следует сопоставить с результатами других методов. Выводы проверяют на независимых данных.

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

Выводы: сопоставьте ранги нескольких методов, объясните возможное влияние и ограничения анализа.

## Выбор моделей и настройка параметров

Модели сравнивают по заранее определённой метрике. Простая базовая модель задаёт ориентир. Перекрёстная проверка — способ оценить качество кандидатов. В неё включают все обучаемые преобразования. Для каждого алгоритма сравнивают варианты параметров. Итоговый выбор делают по средней оценке.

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
```

Dummy задаёт базовый уровень. Логистическая регрессия хорошо интерпретируется. KNN учитывает локальное сходство. Лес и бустинг находят нелинейные зависимости. Подбор ведётся по macro F1.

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

## Оценка качества на тестовой выборке

После выбора параметров модель оценивают на отложенных данных. Для классификации важны ошибки по отдельным классам. Тестовая оценка — проверка обобщающей способности модели. Сравнение метрик показывает влияние дисбаланса. Матрица ошибок уточняет характер ошибок. Кривые помогают сравнить вероятностные прогнозы. Интерпретация объясняет вклад входных полей.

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

Отчёт: сравните CV и тест, укажите ошибки каждого класса и объясните вклад важных признаков. Взвешенная точность использует веса, обратные частоте классов в обучении.

## Сохранение обученной модели

Для дальнейшего использования нужно сохранить обученный пайплайн. Важно зафиксировать ожидаемый формат входных данных. Артефакт модели — объект с алгоритмом и параметрами преобразований. В него включают порядок признаков. Для классификации сохраняют порядок классов. После сериализации модель загружают заново. Контрольный прогноз позволяет проверить результат. Версии библиотек фиксируют для воспроизводимости.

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

## Упаковка результатов моделирования

На предыдущих этапах получены подготовленные таблицы и обученная модель. Для передачи их удобно хранить вместе. Архив — общий контейнер для результатов анализа. Проверяют наличие всех выбранных файлов. Сохраняют описание признаков. Указывают применённые методы обработки. Фиксируют измеренные метрики. Обосновывают выбор модели. Состав архива проверяют перед передачей.

```python
from pathlib import Path
import zipfile

ARCHIVE = Path("data.zip")
FILES = [Path("prepared_train.csv"), Path("prepared_test.csv"), Path("model.joblib")]
missing = [str(path) for path in FILES if not path.is_file()]
if missing:
    raise FileNotFoundError(f"Не найдены файлы: {missing}")
with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in FILES:
        archive.write(path, arcname=path.name)
with zipfile.ZipFile(ARCHIVE) as archive:
    assert archive.testzip() is None
    print(archive.namelist())
```

Отчёт: перечислите файлы, метрики, выбранный алгоритм и основания выбора.

## Разработка интерактивного приложения

Пользователю удобно получать прогноз через простой интерфейс. Для этого нужна страница описания и форма загрузки таблицы. Модель должна принимать исходные признаки в ожидаемом порядке. Приложение — связующее звено между обученным алгоритмом и пользователем.

Скопируйте ячейку в файл `app.py` и запустите `streamlit run app.py`. Используйте только доверенный локальный файл модели.

```python
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("model.joblib")
ID_COL = "id"
PRED_COL = "prediction"
DEFAULT_PREDICTION = "unknown"

st.set_page_config(page_title="Табличное прогнозирование", layout="wide")
page = st.sidebar.radio("Раздел", ["О проекте", "Прогнозирование"])

if page == "О проекте":
    st.title("Табличное прогнозирование")
    st.write("Сервис принимает таблицу признаков и рассчитывает прогноз для каждой записи.")
    st.write("Поля должны соответствовать схеме, использованной при обучении модели.")
    st.write("Сохранённый пайплайн содержит предобработку и обученный алгоритм.")
    if MODEL_PATH.exists():
        try:
            artifact = joblib.load(MODEL_PATH)
            st.write("Входные признаки:", artifact["feature_columns"])
            st.write("Обучающих записей:", artifact.get("training_rows", "не указано"))
            st.write("Целевое поле:", artifact.get("target_column", "не указано"))
            st.write("Классы:", artifact.get("classes", []))
            st.write(
                "Тип модели:", artifact["pipeline"].named_steps["model"].__class__.__name__
            )
        except Exception as error:
            st.warning(f"Не удалось прочитать описание модели: {error}")
else:
    st.title("Прогнозирование")
    uploaded = st.file_uploader("Загрузите таблицу CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.dataframe(df.head(), use_container_width=True)
            identifiers = df[ID_COL] if ID_COL in df else pd.Series(range(1, len(df) + 1))
            artifact = None
            if MODEL_PATH.exists():
                try:
                    artifact = joblib.load(MODEL_PATH)
                except Exception as error:
                    st.warning(f"Ошибка загрузки модели: {error}")
            if artifact is None:
                st.warning("Модель недоступна. Показаны демонстрационные значения.")
                predictions = [DEFAULT_PREDICTION] * len(df)
            else:
                missing = set(artifact["feature_columns"]) - set(df.columns)
                if missing:
                    raise ValueError(f"Отсутствуют входные поля: {sorted(missing)}")
                features = df[artifact["feature_columns"]].copy()
                features = features.replace(r"^\s*$", pd.NA, regex=True)
                features = features.replace(artifact.get("missing_markers", []), pd.NA)
                for col in artifact.get("numeric_columns", []):
                    features[col] = pd.to_numeric(features[col], errors="coerce")
                for col in features:
                    if col not in artifact.get("numeric_columns", []):
                        features[col] = features[col].map(
                            lambda v: str(v) if pd.notna(v) else float("nan")
                        )
                features = features.where(features.notna(), float("nan"))
                predictions = artifact["pipeline"].predict(features)
            result = pd.DataFrame({ID_COL: identifiers.to_numpy(), PRED_COL: predictions})
            st.dataframe(result, use_container_width=True)
            st.download_button(
                "Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
                               file_name="predictions.csv", mime="text/csv")
        except Exception as error:
            st.error(f"Не удалось обработать файл: {error}")
```

## Оформление демонстрационной презентации

Презентация знакомит аудиторию с назначением сервиса. На ней показывают рабочие экраны и последовательность действий. Результат прогнозирования полезно представить на отдельном слайде. Шаблон презентации — основа для последовательного рассказа. Снимки экранов добавляют после запуска сервиса.

План: описание сервиса, страница прогнозирования, загрузка входной таблицы, итоговый файл. Сохраните снимки в папку `screenshots` с именами, указанными в коде.

```python
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

OUTPUT_PATH = Path("service_demo.pptx")
SCREENSHOT_DIR = Path("screenshots")
slides = [
    ("О проекте", "Данные, входные признаки и алгоритм", "home.png"),
    ("Прогнозирование", "Рабочий экран и требования к таблице", "predict.png"),
    ("Загрузка таблицы", "Предварительный просмотр входного файла", "upload.png"),
    ("Результат", "Таблица идентификаторов и прогнозов", "result.png"),
]
presentation = Presentation()
presentation.slide_width = Inches(13.333)
presentation.slide_height = Inches(7.5)
for title, description, image in slides:
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(0.7), Inches(0.4), Inches(12), Inches(0.8))
    box.text_frame.text = title
    box.text_frame.paragraphs[0].font.size = Pt(34)
    subtitle = slide.shapes.add_textbox(Inches(0.7), Inches(1.3), Inches(12), Inches(0.6))
    subtitle.text_frame.text = description
    path = SCREENSHOT_DIR / image
    if path.exists():
        slide.shapes.add_picture(str(path), Inches(0.9), Inches(2), width=Inches(11.5))
    else:
        placeholder = slide.shapes.add_textbox(
            Inches(0.9), Inches(2), Inches(11.5), Inches(4.5)
        )
        placeholder.fill.solid()
        placeholder.fill.fore_color.rgb = RGBColor(235, 239, 245)
        placeholder.text_frame.text = f"Вставить снимок экрана: {image}"
presentation.save(OUTPUT_PATH)
print(OUTPUT_PATH)
```

## Сводный отчёт и упаковка проекта

Завершающий этап объединяет результаты аналитической работы. В отчёте фиксируют исходные условия и принятые решения. Для воспроизведения важно сохранить нужные файлы. Итоговый архив — комплект материалов проекта. Его содержимое проверяют после записи. Отчёт завершают выводами о качестве и применимости модели.

```python
from pathlib import Path
import zipfile

ARCHIVE = Path("data.zip")
FILES = [Path("prepared_train.csv"), Path("prepared_test.csv"),
          Path("model.joblib"), Path("app.py"), Path("service_demo.pptx")]
missing = [str(path) for path in FILES if not path.is_file()]
if missing:
    raise FileNotFoundError(f"Не найдены файлы: {missing}")
with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in FILES:
        archive.write(path, arcname=path.name)
with zipfile.ZipFile(ARCHIVE) as archive:
    assert archive.testzip() is None
    print(archive.namelist())
```

### Сводный отчёт

- Постановка задачи и схема данных
- Разделение и предобработка
- Связи и отбор признаков
- Проверка моделей, гиперпараметры и метрики
- Интерпретация и ограничения
- Сохранение модели, интерфейс и состав итогового архива
