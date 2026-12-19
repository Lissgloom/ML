# Регрессия

## Оглавление

1. [Загрузка и первичная проверка](#загрузка-и-первичная-проверка)
2. [Роли полей и статистики](#роли-полей-и-статистики)
3. [Разбиение выборки](#разбиение-выборки)
4. [Очистка и преобразование признаков](#очистка-и-преобразование-признаков)
5. [Связи между признаками и целью](#связи-между-признаками-и-целью)
6. [Модели и настройка](#модели-и-настройка)
7. [Проверка на отложенных данных](#проверка-на-отложенных-данных)
8. [Сохранение модели и архива](#сохранение-модели-и-архива)
9. [Дополнительные приёмы регрессии](#дополнительные-приёмы-регрессии)

## Загрузка и первичная проверка

```python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

DATA_PATH = "data.csv"
LABELS_PATH = None
SEP = ","
ID_COL = None
TARGET_COL = "target"
GROUP_COL = None
NUM_COLS = None
CAT_COLS = None
SEED = 42
SPLIT_MODE = "random"
EXTRAS = False  # Включите после установки дополнительных библиотек.
```

### Присоединение цели

Для двух файлов без общего ключа заранее проверьте порядок строк.

```python
def read_data(path, labels_path=None):
    frame = pd.read_csv(path, sep=SEP, na_values=["----", "-", "?"])
    if labels_path is None:
        return frame

    labels = pd.read_csv(labels_path, sep=SEP)
    if TARGET_COL in frame:
        raise ValueError("Цель уже есть в основном файле")
    if ID_COL and ID_COL in labels:
        if frame[ID_COL].isna().any() or labels[ID_COL].isna().any():
            raise ValueError("В ключах есть пропуски")
        if not frame[ID_COL].isin(labels[ID_COL]).all():
            raise ValueError("Для части ключей нет меток")
        return frame.merge(
            labels[[ID_COL, TARGET_COL]], on=ID_COL, how="left", validate="m:1"
        )

    if len(frame) != len(labels):
        raise ValueError("Число строк в файлах различается")
    frame[TARGET_COL] = labels[TARGET_COL].to_numpy()
    return frame


if ID_COL == "predict":
    raise ValueError("Выберите другое имя ключа для экспорта")
df = read_data(DATA_PATH, LABELS_PATH)
print(df.shape)
display(df.head())
df.info()
display(df.isna().sum())
```

```python
df = df.replace(r"^\s*(?:----|-|\?)?\s*$", np.nan)
df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
df[TARGET_COL] = df[TARGET_COL].replace([np.inf, -np.inf], np.nan)
display(df[TARGET_COL].describe())

print("Без цели:", df[TARGET_COL].isna().sum())
df = df.dropna(subset=[TARGET_COL]).copy()
```

- Укажите источник, период и смысл одной строки.
- Запишите размер таблицы и число строк без цели.
- Уточните способ сопоставления меток и проверьте несколько примеров.

## Роли полей и статистики

```python
keys = list(dict.fromkeys(c for c in [ID_COL, GROUP_COL] if c))
candidates = df.drop(columns=keys + [TARGET_COL])

# None означает автоматический выбор. Для ручного отбора задайте оба списка.
if NUM_COLS is None and CAT_COLS is None:
    NUM_COLS = candidates.select_dtypes(include="number").columns.tolist()
    CAT_COLS = candidates.columns.difference(NUM_COLS, sort=False).tolist()
NUM_COLS = NUM_COLS or []
CAT_COLS = CAT_COLS or []
FEATURE_COLS = NUM_COLS + CAT_COLS

selected_cols = keys + FEATURE_COLS + [TARGET_COL]
if not FEATURE_COLS or len(set(selected_cols)) != len(selected_cols):
    raise ValueError("Проверьте список признаков и пересечения ролей")
dataset = df[selected_cols].copy()
dataset[NUM_COLS] = dataset[NUM_COLS].apply(pd.to_numeric, errors="coerce")
for col in CAT_COLS:
    dataset[col] = dataset[col].map(str, na_action="ignore").astype(object)

print(dataset.shape, dataset.columns.tolist())
display(dataset.dtypes)
```

```python
roles = dict.fromkeys(keys, "Ключ")
roles.update(dict.fromkeys(NUM_COLS, "Числовой признак"))
roles.update(dict.fromkeys(CAT_COLS, "Категория"))
roles[TARGET_COL] = "Цель"

translations = {}  # Впишите названия и единицы измерения.
dictionary = pd.DataFrame({
    "Поле": dataset.columns,
    "Описание / перевод": dataset.columns.map(translations).fillna(""),
    "Тип": dataset.dtypes.astype(str).values,
    "Назначение": dataset.columns.map(roles),
})
display(dictionary)
```

```python
summary = dataset.describe(include="all").T
summary["missing_cnt"] = dataset.isna().sum()
summary["missing_pct"] = (100 * dataset.isna().mean()).round(2)
summary["n_unique"] = dataset.nunique()

display(summary)
```

- Допишите описания и единицы измерения.
- Отметьте константы, редкие значения и долю пропусков.
- Сопоставьте диапазоны с физическим смыслом полей.

- Исключите ключи и сведения, доступные только после события.
- Проверьте коды категорий, записанные числами.
- Зафиксируйте состав входов и тип цели.

## Разбиение выборки

```python
# Убираем точные повторы до разбиения, чтобы копии не попали в тест.
dataset = dataset.drop_duplicates().reset_index(drop=True)
if SPLIT_MODE == "group":
    if not GROUP_COL or dataset[GROUP_COL].isna().any():
        raise ValueError("Нужен заполненный ключ группы")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    a, b = next(splitter.split(dataset, groups=dataset[GROUP_COL]))
    train_df, test_df = dataset.iloc[a], dataset.iloc[b]
    assert set(train_df[GROUP_COL]).isdisjoint(test_df[GROUP_COL])
elif SPLIT_MODE == "random":
    train_df, test_df = train_test_split(dataset, test_size=0.2, random_state=SEED)
else:
    raise ValueError("Проверьте SPLIT_MODE")

for part in (train_df, test_df):
    print(part.shape)
    display(part[TARGET_COL].describe())
```

- Случайное разбиение подходит для независимых наблюдений.
- Групповое разбиение проверяет перенос на новые объекты. Укажите ключ.
- Сравните квантили цели и размеры частей.

## Очистка и преобразование признаков

### Фильтрация строк

```python
def clean(part):
    before = len(part)
    part = part.drop_duplicates().copy()
    print("Исключено строк:", before - len(part))
    return part


train_df = clean(train_df)
test_df = clean(test_df)

missing = train_df[FEATURE_COLS].isna()
display(pd.DataFrame({"Количество": missing.sum(), "%": 100 * missing.mean()}))
if missing.all().any():
    raise ValueError("Исключите полностью пустые признаки")
```

### Сравнение способов заполнения

Для проверки скройте часть известных чисел. Сравнивайте ошибки по каждому столбцу в его единицах.

```python
if NUM_COLS and len(train_df) >= 10:
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer, KNNImputer

    sample = train_df[NUM_COLS].sample(min(500, len(train_df)), random_state=SEED)
    sample = sample.loc[:, sample.count() >= 5]
    hidden = sample.notna() & (np.random.default_rng(SEED).random(sample.shape) < 0.1)
    for col in sample:
        known = sample[col].dropna().index
        hidden.loc[known[:2], col] = [False, True]

    methods = {
        "Mean": SimpleImputer(strategy="mean"),
        "Median": SimpleImputer(strategy="median"),
        "KNN": KNNImputer(),
        "MICE": IterativeImputer(random_state=SEED, max_iter=5),
    }
    errors = {}
    if sample.shape[1]:
        for label, method in methods.items():
            restored = method.fit_transform(sample.mask(hidden))
            errors[label] = (sample - restored).abs().where(hidden).mean()
        display(pd.DataFrame(errors))
```

### Границы выбросов

При включении ограничения границы пересчитываются внутри каждого разбиения и сохраняются в модели.

```python
CLIP = False
numbers = train_df[NUM_COLS]
if NUM_COLS:
    q1, q3 = numbers.quantile(0.25), numbers.quantile(0.75)
    spread = 1.5 * (q3 - q1)
    low, high = q1 - spread, q3 + spread
    outside = numbers.lt(low) | numbers.gt(high)

    display(pd.DataFrame({"Мин": low, "Макс": high, "За границей": outside.sum()}))
    numbers.iloc[:, :8].plot.box(figsize=(9, 3), rot=30)
    plt.tight_layout()
    plt.show()
```

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

if NUM_COLS and len(numbers) > 3:
    filled = numbers.fillna(numbers.median())
    z = (filled - filled.mean()) / filled.std().replace(0, 1)
    scaled = RobustScaler().fit_transform(filled)
    forest = IsolationForest(random_state=SEED)
    lof = LocalOutlierFactor(n_neighbors=min(20, len(filled) - 1))

    flags = pd.DataFrame({
        "IQR": outside.any(axis=1),
        "Z-score": z.abs().gt(3).any(axis=1),
        "IsolationForest": forest.fit_predict(scaled) == -1,
        "LOF": lof.fit_predict(scaled) == -1,
    }, index=filled.index)
    display(flags.sum(), filled[flags.any(axis=1)].head())
```

### Подготовка входов

```python
X_train, X_test = train_df[FEATURE_COLS], test_df[FEATURE_COLS]
y_train, y_test = train_df[TARGET_COL], test_df[TARGET_COL]

numeric = []
if CLIP and NUM_COLS:
    from feature_engine.outliers import Winsorizer

    numeric.append(("clip", Winsorizer(
        capping_method="iqr", tail="both", fold=1.5, missing_values="ignore"
    )))
numeric.extend([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),  # Альтернатива: RobustScaler()
])
if NUM_COLS:
    from sklearn.preprocessing import PolynomialFeatures

    numeric.append(("pairs", PolynomialFeatures(degree=2, include_bias=False)))

categorical = Pipeline([
    ("fill", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocessor = ColumnTransformer([
    ("num", Pipeline(numeric), NUM_COLS),
    ("cat", categorical, CAT_COLS),
], verbose_feature_names_out=True)

prep_train = preprocessor.fit_transform(X_train)
prep_test = preprocessor.transform(X_test)
columns = preprocessor.get_feature_names_out()
print(prep_train.shape, prep_test.shape)
```

| Приём | Когда выбирать |
|---|---|
| Медиана / среднее | Медиана устойчива к длинному хвосту, среднее подходит для симметричных данных |
| Мода | Частая категория даёт простой ориентир для заполнения |
| KNN / MICE | Соседи полезны при сходных масштабах, итерации используют связи полей |
| IQR | Проверьте крайние значения до ограничения. Для CLIP установите feature-engine |
| StandardScaler / RobustScaler | Первый приводит дисперсию к единице, второй опирается на квартили |
| OneHotEncoder | Сохраняет независимость категорий и допускает новые значения |

Квадраты и попарные произведения помогают линейным моделям учитывать кривизну. При большом числе полей отключите шаг pairs и сравните ошибку.

- Запишите число исключённых строк и причину.
- Сопоставьте ошибки заполнения и доли выбросов.
- Укажите размерность до и после преобразований.

### Экспорт таблиц

```python
def prepared(matrix, part):
    frame = pd.DataFrame(matrix, columns=columns, index=part.index)
    return pd.concat([part[keys], frame, part[[TARGET_COL]]], axis=1)


train_prep = prepared(prep_train, train_df)
test_prep = prepared(prep_test, test_df)
combined = pd.concat([train_prep, test_prep])
tables = {
    "train_prep.csv": train_prep,
    "test_prep.csv": test_prep,
    "data_prep.csv": combined,
}
for path, table in tables.items():
    table.to_csv(path, index=False, sep=SEP)


def pack(paths):
    with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path)
        for item in archive.infolist():
            print(item.filename, item.file_size, "байт")


pack(tables)
```

- Укажите размеры частей и итоговое число признаков.
- Объясните выбор заполнения и шкалы с опорой на диагностику.
- В data.zip входят train_prep и test_prep, в data_prep сначала идут строки обучения.

## Связи между признаками и целью

| Пара | Метод | Что проверяем |
|---|---|---|
| Входы | Пирсон | Линейную связь |
| Входы | Спирмен | Монотонность по рангам при крайних значениях |
| Входы | VIF | Избыточность поля при совместном учёте остальных |
| Вход и цель | F статистика | Линейный эффект одного поля |
| Вход и цель | Взаимная информация | В том числе нелинейную зависимость |
| Вход и цель | Случайный лес | Вклад в разбиения деревьев с учётом других входов |

```python
analysis = train_prep[columns].copy()
response = y_train.copy()
```

```python
analysis = analysis.loc[:, analysis.nunique() > 1]
if analysis.empty:
    raise ValueError("Нет изменяющихся признаков")

for method in ["pearson", "spearman"]:
    corr = analysis.corr(method=method)
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper).stack()
    display(pairs.loc[pairs.abs().nlargest(10).index].rename(method))

    plt.figure(figsize=(9, 6))
    sns.heatmap(corr.iloc[:15, :15], cmap="vlag", center=0, vmin=-1, vmax=1)
    plt.title(method)
    plt.tight_layout()
    plt.show()
```

### Избыточность признаков

Возьмите до 20 полей. Для категорий исключите одну индикаторную колонку на группу, если требуется устранить точную линейную зависимость.

```python
from sklearn.linear_model import LinearRegression

subset = analysis.iloc[:, :20]
vif = {}
for field in subset:
    others = subset.drop(columns=field)
    if others.shape[1] == 0:
        vif[field] = 1.0
        continue

    fit = LinearRegression().fit(others, subset[field])
    r2 = fit.score(others, subset[field])
    vif[field] = np.inf if r2 >= 1 - 1e-10 else 1 / (1 - r2)

display(pd.Series(vif, name="VIF").sort_values()[::-1])
```

- Укажите сильнейшую пару и направление связи.
- Объясните расхождение ранговой и линейной оценок.
- При высоком VIF сравните качество без дублирующего поля.

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression, mutual_info_regression

forest = RandomForestRegressor(n_estimators=80, random_state=SEED)
forest.fit(analysis, response)
discrete = analysis.columns.str.startswith("cat__")
scores = pd.DataFrame(index=analysis.columns)
scores["F"] = f_regression(analysis, response)[0]
scores["MI"] = mutual_info_regression(
    analysis, response, discrete_features=discrete, random_state=SEED
)
scores["Forest"] = forest.feature_importances_

ranking = scores.rank(pct=True).mean(axis=1).nlargest(10)
display(scores.loc[ranking.index])
print(ranking.index.tolist())
```

```python
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for field, ax in zip(scores, axes.flat):
    scores[field].nlargest(10).sort_values().plot.barh(ax=ax, title=field)

axes[1, 1].remove()
plt.tight_layout()
plt.show()
```

- Назовите лидеров по среднему рангу.
- Проверьте, доступны ли эти признаки при прогнозе.
- Оцените устойчивость списка на другой обучающей части.

## Модели и настройка

```python
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import KFold

models = {
    "Dummy": (DummyRegressor(), {"strategy": ["mean", "median"]}),
    "Linear": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"alpha": [0.1, 1, 10]}),
    "Lasso": (Lasso(max_iter=5000), {"alpha": [0.01, 0.1]}),
    "Elastic": (ElasticNet(max_iter=5000), {"alpha": [0.01, 0.1]}),
    "Forest": (RandomForestRegressor(random_state=SEED), {"max_depth": [6, None]}),
    "Hist": (HistGradientBoostingRegressor(random_state=SEED), {"max_leaf_nodes": [7, 15]}),
    "Boost": (GradientBoostingRegressor(random_state=SEED), {"n_estimators": [40, 80]}),
}

if GROUP_COL:
    cv = GroupKFold(n_splits=3)
    folds = list(cv.split(X_train, y_train, train_df[GROUP_COL]))
else:
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_train, y_train))
```

### Сравнение на одинаковых разбиениях

```python
scoring = "neg_root_mean_squared_error"
searches = {}
rows = []
for name, (estimator, params) in models.items():
    pipeline = Pipeline([("prep", preprocessor), ("model", estimator)])
    grid = {"model__" + key: values for key, values in params.items()}
    search = GridSearchCV(pipeline, grid, scoring=scoring, cv=folds, error_score="raise")
    search.fit(X_train, y_train)
    searches[name] = search
    rows.append({
        "Модель": name,
        scoring: search.best_score_,
        "Разброс": search.cv_results_["std_test_score"][search.best_index_],
        "Параметры": search.best_params_,
    })

results = pd.DataFrame(rows).set_index("Модель")
winner = results[scoring].idxmax()
best_model = searches[winner].best_estimator_
display(results)
print("По кросс-валидации:", winner)
```

- Dummy показывает качество простого ориентира.
- Линейная модель задаёт ориентир, Ridge сглаживает веса, Lasso отбирает поля, ElasticNet сочетает штрафы. Выше отрицательная RMSE означает меньшую ошибку.
- Лес усредняет деревья, бустинг последовательно исправляет ошибки. Гистограммы ускоряют поиск разбиений. Сравните выигрыш с разбросом оценок.

## Проверка на отложенных данных

```python
test_scores = {}
nonzero = y_test != 0
for name, search in searches.items():
    pred = search.predict(X_test)
    mse = metrics.mean_squared_error(y_test, pred)
    mape = np.nan
    if nonzero.any():
        mape = metrics.mean_absolute_percentage_error(y_test[nonzero], pred[nonzero])
    test_scores[name] = {
        "MAE": metrics.mean_absolute_error(y_test, pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAPE (%)": 100 * mape,
        "R²": metrics.r2_score(y_test, pred),
    }

print("Исключено из MAPE:", (~nonzero).sum())
display(pd.DataFrame(test_scores).T)
prediction = best_model.predict(X_test)
print(winner, test_scores[winner])
```

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(y_test, prediction, alpha=0.5)
limits = [y_test.min(), y_test.max()]
axes[0].plot(limits, limits, "k--")
axes[0].set(xlabel="Факт", ylabel="Прогноз")

axes[1].scatter(prediction, y_test - prediction, alpha=0.5)
axes[1].axhline(0, color="black")
axes[1].set(xlabel="Прогноз", ylabel="Остаток")
plt.tight_layout()
plt.show()
```

- Выразите MAE в единицах цели.
- Сравните RMSE с MAE и оцените крупные промахи.
- Опишите смещение остатков и диапазон с наибольшей ошибкой.

## Сохранение модели и архива

```python
import pickle

artifact = {
    "pipeline": best_model,
    "feature_cols": list(X_train.columns),
    "id_col": ID_COL,
    "target_col": TARGET_COL,
    "metrics": test_scores[winner],
    "rows": len(X_train),
    "sep": SEP,
    "categories": CAT_COLS,
}
joblib.dump(artifact, "model.joblib")
# with open("model.pkl", "wb") as stream:
#     pickle.dump(artifact, stream)

loaded = joblib.load("model.joblib")
check = loaded["pipeline"].predict(X_test.head())
np.testing.assert_array_equal(check, prediction[:len(check)])
print(check)
```

- Укажите имя модели и параметры.
- Перечислите поля для прогноза в исходном порядке.
- Запишите результат сверки после загрузки.

```python
files = [*tables, "model.joblib"]
pack(files)
```

- Опишите выявленные связи и ограничения анализа.
- Сравните выбранную модель с Dummy и приведите тестовые метрики.
- В архиве три подготовленные таблицы и модель, принимающая исходные признаки.

## Дополнительные приёмы регрессии

Включите EXTRAS после установки optuna, shap, catboost, xgboost и lightgbm.

### Логарифмирование положительной цели

```python
from sklearn.compose import TransformedTargetRegressor

if y_train.min() >= 0:
    log_model = TransformedTargetRegressor(
        regressor=best_model,
        func=np.log1p,
        inverse_func=np.expm1,
    )
    errors = -cross_val_score(log_model, X_train, y_train, cv=folds, scoring=scoring)
    print("RMSE в исходных единицах:", errors.mean())
    log_model.fit(X_train, y_train)
    print(log_model.predict(X_test.head()))
```

### Подбор параметров с Optuna

```python
if EXTRAS:
    import optuna
    from sklearn.base import clone

    def objective(trial):
        candidate = clone(searches["Forest"].best_estimator_)
        depth = trial.suggest_int("depth", 3, 15)
        size = trial.suggest_int("leaf", 1, 8)
        candidate.set_params(model__max_depth=depth, model__min_samples_leaf=size)

        values = cross_val_score(candidate, X_train, y_train, cv=folds, scoring=scoring)
        return values.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10)
    print(study.best_params, study.best_value)
```

### Объяснение прогноза леса

```python
if EXTRAS:
    import shap

    fitted = searches["Forest"].best_estimator_
    transform = fitted["prep"]
    features = transform.get_feature_names_out()
    example = transform.transform(X_test.head())

    explainer = shap.TreeExplainer(fitted["model"])
    values = explainer(example).values

    impact = pd.Series(values[0], index=features)
    display(impact.loc[impact.abs().nlargest(10).index])
```

### Сравнение библиотек бустинга

```python
if EXTRAS:
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor

    boosters = [
        CatBoostRegressor(iterations=80, verbose=False, random_seed=SEED),
        XGBRegressor(n_estimators=80, random_state=SEED),
        LGBMRegressor(n_estimators=80, verbosity=-1, random_state=SEED),
    ]
    target = y_train
    for booster in boosters:
        candidate = Pipeline([("prep", preprocessor), ("model", booster)])
        values = cross_val_score(candidate, X_train, target, cv=folds, scoring=scoring)
        print(type(booster).__name__, values.mean(), values.std())
```
