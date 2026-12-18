# Классификация сердечные заболевания

Практический эксперимент на учебной таблице.

## Оглавление

- [Практика постановка задачи и первичный анализ](#практика-постановка-задачи-и-первичный-анализ)
  - [Словарь полей учебной таблицы](#словарь-полей-учебной-таблицы)
- [Практика пропуски и кодирование](#практика-пропуски-и-кодирование)
- [Практика выбросы и аномалии](#практика-выбросы-и-аномалии)
- [Практика генерация признаков и масштабирование](#практика-генерация-признаков-и-масштабирование)
- [Практика связь с целью](#практика-связь-с-целью)
- [Практика базовые модели подбор и проверка](#практика-базовые-модели-подбор-и-проверка)
- [Практика поиск Optuna](#практика-поиск-optuna)
- [Практика интерпретация прогноза](#практика-интерпретация-прогноза)
  - [Дополнительный эксперимент на данных практикума](#дополнительный-эксперимент-на-данных-практикума)
  - [Итоги практической части](#итоги-практической-части)

## Практика постановка задачи и первичный анализ

Учебный синтетический набор описывает физиологические показатели и категорию риска сердечного приступа. Цель работы — исследовать связи и качество прогноза. Каждый интервал риска рассматривается как отдельный класс.

### Словарь полей учебной таблицы

| Поле | Смысл | Тип и роль |
| --- | --- | --- |
| age | Возраст | Числовой признак |
| sex | Пол | Номинальная категория |
| chest pain type | Тип боли в груди | Порядковая категория |
| resting blood pressure | Давление в покое | Числовой признак |
| serum cholestoral in mg/dl | Холестерин | Числовой признак |
| fasting blood sugar < 120 mg/dl | Показатель сахара | Бинарный признак |
| maximum heart rate achieved | Максимальная частота пульса | Числовой признак |
| exercise induced angina | Стенокардия при нагрузке | Бинарный признак |
| number of major vessels | Количество крупных сосудов | Дискретный признак |
| prob of heart attack | Интервал риска | Цель |

Одна запись соответствует условному человеку. Таблица синтетическая, а изучаемые закономерности служат учебным примером. Показатель риска моделируется из имеющихся признаков; проект не предназначен для медицинской диагностики.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/harry_potter.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "prob of heart attack"
GROUP_COL = None
DROP_CLASSES = []

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="one_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(["----", "?"], np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

for col in ["age", "resting blood pressure", "serum cholestoral in mg/dl",
            "maximum heart rate achieved", "number of major vessels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print(df.shape)
display(df.head())
df.info()
display(df[TARGET_COL].value_counts(dropna=False).head(20))
field_dictionary = pd.DataFrame({
    "поле": df.columns,
    "описание": ["уточнить" for c in df.columns],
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

## Практика пропуски и кодирование

Минус в бинарных полях означает отрицательный ответ. Сравниваем ошибки восстановления на искусственных пропусках.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/harry_potter.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "prob of heart attack"
GROUP_COL = None
DROP_CLASSES = []

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="one_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(["----", "?"], np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

for col in ["age", "resting blood pressure", "serum cholestoral in mg/dl",
            "maximum heart rate achieved", "number of major vessels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")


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
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)

print("После обработки:", np.isnan(preprocessor.fit_transform(X_train)).sum())
```

## Практика выбросы и аномалии

Пограничные значения могут быть содержательными. Флаги используются для диагностики, наблюдения сохраняются.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/harry_potter.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "prob of heart attack"
GROUP_COL = None
DROP_CLASSES = []

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="one_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(["----", "?"], np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

for col in ["age", "resting blood pressure", "serum cholestoral in mg/dl",
            "maximum heart rate achieved", "number of major vessels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")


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

## Практика генерация признаков и масштабирование

Проверяем арифметические преобразования и размерность признаков. В моделях масштабирование обучается внутри каждого сгиба.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/harry_potter.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "prob of heart attack"
GROUP_COL = None
DROP_CLASSES = []

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="one_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(["----", "?"], np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

for col in ["age", "resting blood pressure", "serum cholestoral in mg/dl",
            "maximum heart rate achieved", "number of major vessels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")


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

## Практика связь с целью

Проверяем линейную и нелинейную связь, а также важность по ансамблю.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/harry_potter.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "prob of heart attack"
GROUP_COL = None
DROP_CLASSES = []

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="one_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(["----", "?"], np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

for col in ["age", "resting blood pressure", "serum cholestoral in mg/dl",
            "maximum heart rate achieved", "number of major vessels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")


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
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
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

## Практика базовые модели подбор и проверка

Сравниваем модели по перекрёстной проверке. Тестовые метрики служат независимой оценкой.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/harry_potter.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "prob of heart attack"
GROUP_COL = None
DROP_CLASSES = []

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="one_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(["----", "?"], np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

for col in ["age", "resting blood pressure", "serum cholestoral in mg/dl",
            "maximum heart rate achieved", "number of major vessels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")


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
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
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

## Практика поиск Optuna

Повторяем подбор параметров на тех же сгибах и сравниваем оценки.

```python
import optuna
from sklearn.model_selection import cross_val_score

N_TRIALS = 3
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

## Практика интерпретация прогноза

График показывает вклад преобразованных признаков в прогноз выбранной модели.

```python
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

### Дополнительный эксперимент на данных практикума

Сравниваем признаки исходного набора с физиологическими преобразованиями. В исходном проекте рассматривались разные способы восстановления числовых полей и расширенный набор признаков. Ниже показан воспроизводимый сравнительный эксперимент со средними оценками по одинаковым сгибам.

```python
from pathlib import Path
import pandas as pd
import numpy as np

DATA_PATH = Path("data/harry_potter.csv")
LABELS_PATH = None  # Например, Path("data/labels.csv")
ID_COL = None
TARGET_COL = "prob of heart attack"
GROUP_COL = None
DROP_CLASSES = []

df = pd.read_csv(DATA_PATH)
if LABELS_PATH is not None:
    if ID_COL is None:
        raise ValueError("Укажите идентификатор для объединения")
    labels = pd.read_csv(LABELS_PATH)
    df = df.merge(labels[[ID_COL, TARGET_COL]], on=ID_COL,
                  how="left", validate="one_to_one")

# Одиночный минус можно убрать из списка, если это допустимая категория.
df = df.replace(r"^\s*$", np.nan, regex=True)
df = df.replace(["----", "?"], np.nan)
df = df.dropna(subset=[TARGET_COL])
df = df.loc[~df[TARGET_COL].isin(DROP_CLASSES)].drop_duplicates().reset_index(drop=True)
feature_cols = [c for c in df.columns if c not in (ID_COL, TARGET_COL, GROUP_COL)]

for col in ["age", "resting blood pressure", "serum cholestoral in mg/dl",
            "maximum heart rate achieved", "number of major vessels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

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
    ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
    ("encode", encoders[ENCODER]),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("category", category_pipe, cat_cols),
], verbose_feature_names_out=False)

from importlib.metadata import version
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score
from sklearn.metrics import make_scorer, f1_score

for package in ("pandas", "numpy", "scikit-learn", "scipy", "optuna", "shap"):
    print(package, version(package))

# Детерминированные признаки по физиологическим соотношениям.
for frame in (X_train, X_test):
    age = frame["age"]
    rate = frame["maximum heart rate achieved"]
    pressure = frame["resting blood pressure"]
    cholesterol = frame["serum cholestoral in mg/dl"]
    vessels = frame["number of major vessels"]
    frame["hr_fraction_age_expected"] = rate / (220 - age).replace(0, np.nan)
    frame["log_cholesterol"] = np.log1p(cholesterol.clip(lower=0))
    frame["age_squared"] = age ** 2
    frame["pressure_hr_interaction"] = pressure * rate
    frame["age_vessels"] = age * vessels

extended_cols = ["hr_fraction_age_expected", "log_cholesterol", "age_squared",
                 "pressure_hr_interaction", "age_vessels"]
display(X_train[extended_cols].describe().T)
palette = "muted"
sns.set_theme(style="whitegrid", palette=palette)
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(X_train[extended_cols].corr(), cmap="RdPu", center=0, annot=True, ax=ax)
plt.tight_layout()
plt.show()

from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, KFold

# Сравниваем исходные и расширенные признаки, медиану и MICE на одних сгибах.
original_cols = [c for c in X_train if c not in extended_cols]
results = []
if TASK == "classification":
    estimator = RandomForestClassifier(n_estimators=80, random_state=SEED)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    scoring = "f1_macro"
else:
    estimator = GradientBoostingRegressor(n_estimators=60, random_state=SEED)
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    scoring = "neg_mean_absolute_error"
for name, selected in [("Исходные", original_cols), ("Расширенные", list(X_train))]:
    numeric = X_train[selected].select_dtypes(include="number").columns.tolist()
    categorical = [c for c in selected if c not in numeric]
    for method in ("median", "mice"):
        imputer = (SimpleImputer(strategy="median", keep_empty_features=True)
                   if method == "median"
                   else IterativeImputer(random_state=SEED, keep_empty_features=True))
        preprocessor = ColumnTransformer([
            ("num", Pipeline([("scale", StandardScaler()), ("fill", imputer)]), numeric),
            ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                              ("encode", OneHotEncoder(
                                  handle_unknown="ignore", sparse_output=False
                              ))]),
             categorical),
        ])
        pipe = Pipeline([("prepare", preprocessor), ("model", estimator)])
        values = cross_val_score(pipe, X_train[selected], y_train, cv=cv, scoring=scoring)
        results.append({"Признаки": name, "Импутация": method,
                        "Средняя CV": values.mean(), "Разброс": values.std()})
display(pd.DataFrame(results).sort_values("Средняя CV").iloc[::-1])
```

### Итоги практической части

- Разбиение сохранило доли классов, 242 записи использованы для обучения и 61 для теста.
- В обучающих данных у 110 записей отсутствует тип боли в груди. KNN дал минимальную MAE восстановления искусственных пропусков, MICE дал минимальную RMSE. Медиана остаётся простым устойчивым вариантом, после преобразования пропусков нет.
- На одинаковых сгибах расширенный набор признаков с медианной импутацией улучшил среднюю macro F1 случайного леса с 0,268 до 0,281.
- По перекрёстной проверке выбран градиентный бустинг. На отложенной выборке macro F1 равна 0,299, weighted F1 равна 0,532, а сбалансированная точность равна 0,298. У базового классификатора macro F1 равна 0,140.
- Высокая оценка на обучении и гораздо меньшая на тесте указывают на переобучение. Наиболее редкая категория осталась без правильных прогнозов. Следующий эксперимент может сравнить ограничение глубины и веса классов на валидации.
- В исходном семестровом исследовании применялись другие преобразования и настройки, там по перекрёстной проверке победил случайный лес. Здесь результаты относятся к заново выполненному эксперименту.
