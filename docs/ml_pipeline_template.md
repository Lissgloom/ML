# Классификация нескольких классов

## Оглавление

1. [Загрузка исходных данных и отбор полей](#загрузка-исходных-данных-и-отбор-полей)
2. [Проектирование структуры хранения записей](#проектирование-структуры-хранения-записей)
3. [Разделение данных на выборки](#разделение-данных-на-выборки)
4. [Очистка и предобработка признаков](#очистка-и-предобработка-признаков)
5. [Словарь атрибутов и описательные статистики](#словарь-атрибутов-и-описательные-статистики)
6. [Фиксация подготовленных данных](#фиксация-подготовленных-данных)
7. [Выбор методов анализа взаимосвязей](#выбор-методов-анализа-взаимосвязей)
8. [Оценка связей между входными признаками](#оценка-связей-между-входными-признаками)
9. [Оценка влияния признаков на цель](#оценка-влияния-признаков-на-цель)
10. [Выбор моделей и настройка параметров](#выбор-моделей-и-настройка-параметров)
11. [Оценка качества на тестовой выборке](#оценка-качества-на-тестовой-выборке)
12. [Сохранение обученной модели](#сохранение-обученной-модели)
13. [Упаковка результатов моделирования](#упаковка-результатов-моделирования)
14. [Разработка интерактивного приложения](#разработка-интерактивного-приложения)
15. [Оформление демонстрационной презентации](#оформление-демонстрационной-презентации)
16. [Сводный отчёт и упаковка проекта](#сводный-отчёт-и-упаковка-проекта)

## Загрузка исходных данных и отбор полей

Работа начинается с определения источника и смысла записей. Результат загрузки — таблица с выделенными признаками и целью.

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
DROP_CLASSES = []
NUM_COLS = None
CAT_COLS = None
SEED = 42
SPLIT_MODE = "stratified"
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
display(df[TARGET_COL].value_counts(dropna=False))

print("Без цели:", df[TARGET_COL].isna().sum())
df = df.dropna(subset=[TARGET_COL]).copy()
```

- Укажите источник, период и смысл одной строки.
- Запишите размер таблицы и число строк без цели.
- Уточните способ сопоставления меток и проверьте несколько примеров.

## Проектирование структуры хранения записей

У каждого поля есть ожидаемый тип и назначение. Схема — описание этих требований. Проверка позволяет обнаружить ошибки структуры до анализа.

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

- Исключите ключи и сведения, доступные только после события.
- Проверьте коды категорий, записанные числами.
- Зафиксируйте состав входов и тип цели.

## Разделение данных на выборки

Оценивать модель следует на ранее неизвестных наблюдениях. Разбиение — способ получить такие наблюдения. При наличии групп учитывают их целостность. Для несбалансированных классов полезна стратификация.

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
elif SPLIT_MODE in ("random", "stratified"):
    strata = dataset[TARGET_COL] if SPLIT_MODE == "stratified" else None
    train_df, test_df = train_test_split(
        dataset, test_size=0.2, random_state=SEED, stratify=strata
    )
else:
    raise ValueError("Проверьте SPLIT_MODE")

for part in (train_df, test_df):
    print(part.shape)
    display(part[TARGET_COL].value_counts(normalize=True))
```

- Случайное разбиение подходит для независимых наблюдений.
- Групповое разбиение проверяет перенос на новые объекты. Укажите ключ.
- Стратификация сохраняет доли классов. Сравните их в двух частях.

## Очистка и предобработка признаков

Качество исходных измерений влияет на весь последующий анализ. Предобработка — последовательность преобразований исходных полей. Сначала выявляют некорректные значения и пропуски. Затем сравнивают способы заполнения и ищут аномалии. Параметры преобразований определяют по обучающим данным.

### Фильтрация строк

```python
def clean(part):
    before = len(part)
    part = part.loc[~part[TARGET_COL].isin(DROP_CLASSES)]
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

- Запишите число исключённых строк и причину.
- Сопоставьте ошибки заполнения и доли выбросов.
- Укажите размерность до и после преобразований.

## Словарь атрибутов и описательные статистики

Перед моделированием полезно собрать информацию о каждом поле. Словарь атрибутов — основа согласованного описания данных. Для числовых полей важны диапазон и разброс. Для категориальных полей полезно число уникальных значений. Доля пропусков показывает полноту записей. Статистика помогает выбрать подходы к обработке.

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

## Фиксация подготовленных данных

После преобразования таблиц полезно сохранить результаты текущего этапа. Архив — компактный способ передачи подготовленных файлов. Сохраняют обучающую и тестовую таблицы. Для обеих фиксируют порядок признаков. Затем проверяют состав архива. В отчёте описывают применённые преобразования. Отдельно указывают особенности исходных данных.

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

## Выбор методов анализа взаимосвязей

Зависимости признаков бывают линейными и монотонными. Отдельно изучают влияние каждого поля на целевую переменную. Набор методов — средство проверить эти свойства с разных сторон.

| Пара | Метод | Что проверяем |
|---|---|---|
| Входы | Пирсон | Линейную связь |
| Входы | Спирмен | Монотонность по рангам при крайних значениях |
| Входы | VIF | Избыточность поля при совместном учёте остальных |
| Вход и цель | ANOVA | Различие средних по классам |
| Вход и цель | Краскел и Уоллис | Различие распределений по рангам |
| Вход и цель | Взаимная информация | В том числе нелинейную зависимость |
| Вход и цель | Случайный лес | Вклад в разбиения деревьев с учётом других входов |

```python
analysis = train_prep[columns].copy()
response = y_train.copy()
```

### Отдельный анализ готовых данных

Для запуска с этого места выполните конфигурацию и определение read_data. Укажите файл только с обучающими строками или задайте границу обучения в общем файле. Этот вариант предназначен для анализа связей.

```python
USE_FILES = False
if USE_FILES:
    ready = read_data("data_prep.csv", "labels.csv")
    train_rows = len(ready)  # Для общего файла укажите размер обучающей части.
    ready = ready.iloc[:train_rows]
    response = ready[TARGET_COL]
    analysis = ready.drop(columns=[TARGET_COL, ID_COL, GROUP_COL], errors="ignore")
    analysis = analysis.select_dtypes(include="number")
```

## Оценка связей между входными признаками

Избыточность признаков способна усложнить модель. Корреляции помогают обнаружить связанные поля. Тепловая карта — удобное представление результатов. Проверка мультиколлинеарности дополняет парные сравнения.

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

## Оценка влияния признаков на цель

Связь с целью определяет потенциальную полезность признаков. Разные статистические методы чувствительны к разным зависимостям. Важность признака — количественная оценка его вклада в прогноз. Ранг следует сопоставить с результатами других методов. Выводы проверяют на независимых данных.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from scipy.stats import kruskal

forest = RandomForestClassifier(n_estimators=80, random_state=SEED)
forest.fit(analysis, response)
discrete = analysis.columns.str.startswith("cat__")
scores = pd.DataFrame(index=analysis.columns)
scores["ANOVA"] = f_classif(analysis, response)[0]
scores["MI"] = mutual_info_classif(
    analysis, response, discrete_features=discrete, random_state=SEED
)
scores["Forest"] = forest.feature_importances_

groups = [part for _, part in analysis.groupby(response, observed=True)]
scores["Kruskal"] = [
    kruskal(*(part[col] for part in groups)).statistic for col in analysis
]

ranking = scores.rank(pct=True).mean(axis=1).nlargest(10)
display(scores.loc[ranking.index])
print(ranking.index.tolist())
```

```python
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for field, ax in zip(scores, axes.flat):
    scores[field].nlargest(10).sort_values().plot.barh(ax=ax, title=field)


plt.tight_layout()
plt.show()
```

- Назовите лидеров по среднему рангу.
- Проверьте, доступны ли эти признаки при прогнозе.
- Оцените устойчивость списка на другой обучающей части.

## Выбор моделей и настройка параметров

Модели сравнивают по заранее определённой метрике. Простая базовая модель задаёт ориентир. Перекрёстная проверка — способ оценить качество кандидатов. В неё включают все обучаемые преобразования. Для каждого алгоритма сравнивают варианты параметров. Итоговый выбор делают по средней оценке.

```python
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold

models = {
    "Dummy": (DummyClassifier(strategy="prior"), {}),
    "Logistic": (LogisticRegression(max_iter=1000), {"C": [0.1, 1, 10]}),
    "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5]}),
    "Forest": (RandomForestClassifier(random_state=SEED), {"max_depth": [6, None]}),
    "Hist": (HistGradientBoostingClassifier(random_state=SEED), {"max_leaf_nodes": [7, 15]}),
}

if GROUP_COL:
    cv = GroupKFold(n_splits=3)
    folds = list(cv.split(X_train, y_train, train_df[GROUP_COL]))
else:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(cv.split(X_train, y_train))
```

### Сравнение на одинаковых разбиениях

```python
scoring = "f1_macro"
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
- Логистическая модель проверяет линейную границу, KNN использует близость наблюдений.
- Лес усредняет деревья, бустинг последовательно исправляет ошибки. Гистограммы ускоряют поиск разбиений. Сравните выигрыш с разбросом оценок.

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

## Оценка качества на тестовой выборке

После выбора параметров модель оценивают на отложенных данных. Для классификации важны ошибки по отдельным классам. Тестовая оценка — проверка обобщающей способности модели. Сравнение метрик показывает влияние дисбаланса. Матрица ошибок уточняет характер ошибок. Кривые помогают сравнить вероятностные прогнозы. Интерпретация объясняет вклад входных полей.

```python
from sklearn.utils.class_weight import compute_sample_weight

weights = compute_sample_weight("balanced", y_test)
test_scores = {}
for name, search in searches.items():
    pred = search.predict(X_test)
    test_scores[name] = {
        "accuracy": metrics.accuracy_score(y_test, pred),
        "balanced_accuracy": metrics.balanced_accuracy_score(y_test, pred),
        "weighted accuracy": metrics.accuracy_score(y_test, pred, sample_weight=weights),
        "F1 weighted": metrics.f1_score(y_test, pred, average="weighted", zero_division=0),
        "F1 macro": metrics.f1_score(y_test, pred, average="macro", zero_division=0),
    }

display(pd.DataFrame(test_scores).T)
prediction = best_model.predict(X_test)
print(winner, test_scores[winner])
print(metrics.classification_report(y_test, prediction, zero_division=0))
metrics.ConfusionMatrixDisplay.from_predictions(y_test, prediction)
plt.tight_layout()
plt.show()
```

### ROC для каждого класса

При обратных частотах классов weighted accuracy совпадает с balanced accuracy. Для учёта стоимости ошибок задайте собственные веса.

```python
proba = best_model.predict_proba(X_test)
classes = best_model.classes_
truth = y_test.to_numpy()[:, None] == classes
grid = np.linspace(0, 1, 501)
curves, areas = [], []

plt.figure(figsize=(7, 5))
for i, label in enumerate(classes):
    actual = truth[:, i]
    if actual.all() or not actual.any():
        print("Недостаточно примеров:", label)
        continue
    x, y, _ = metrics.roc_curve(actual, proba[:, i])
    areas.append(metrics.auc(x, y))
    curves.append(np.interp(grid, x, y))
    plt.plot(x, y, label=f"{label}: {areas[-1]:.3f}")

if curves:
    x, y, _ = metrics.roc_curve(truth.ravel(), proba.ravel())
    plt.plot(x, y, "--", label=f"micro: {metrics.auc(x, y):.3f}")
    plt.plot(grid, np.mean(curves, axis=0), ":", label=f"macro: {np.mean(areas):.3f}")
    plt.plot([0, 1], [0, 1], color="grey")
    plt.xlabel("Доля ложных срабатываний")
    plt.ylabel("Полнота")
    plt.legend()
    plt.show()
```

- Сравните F1 macro на тесте и при подборе.
- Назовите самую частую путаницу классов и цену ошибки.
- Сопоставьте micro и macro AUC с долями редких классов.

## Сохранение обученной модели

Для дальнейшего использования нужно сохранить обученный пайплайн. Важно зафиксировать ожидаемый формат входных данных. Артефакт модели — объект с алгоритмом и параметрами преобразований. В него включают порядок признаков. Для классификации сохраняют порядок классов. После сериализации модель загружают заново. Контрольный прогноз позволяет проверить результат. Версии библиотек фиксируют для воспроизводимости.

```python
import pickle

artifact = {
    "pipeline": best_model,
    "feature_cols": list(X_train.columns),
    "classes": list(best_model.classes_),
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

## Упаковка результатов моделирования

На предыдущих этапах получены подготовленные таблицы и обученная модель. Для передачи их удобно хранить вместе. Архив — общий контейнер для результатов анализа. Проверяют наличие всех выбранных файлов. Сохраняют описание признаков. Указывают применённые методы обработки. Фиксируют измеренные метрики. Обосновывают выбор модели. Состав архива проверяют перед передачей.

```python
files = [*tables, "model.joblib"]
pack(files)
```

- Опишите выявленные связи и ограничения анализа.
- Сравните выбранную модель с Dummy и приведите тестовые метрики.
- В архиве три подготовленные таблицы и модель, принимающая исходные признаки.

## Разработка интерактивного приложения

Пользователю удобно получать прогноз через простой интерфейс. Для этого нужна страница описания и форма загрузки таблицы. Модель должна принимать исходные признаки в ожидаемом порядке. Приложение — связующее звено между обученным алгоритмом и пользователем.

Запустите ячейку, затем выполните в терминале `streamlit run app.py`. Храните model.joblib рядом со скриптом.

```python
app_source = '''from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Прогноз по таблице", layout="wide")
MODEL_PATH = Path(__file__).with_name("model.joblib")
PRED_COL = "predict"

artifact = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else {}
model = artifact.get("pipeline")
ID_COL = artifact.get("id_col") or "id"
features = artifact.get("feature_cols", [])
sep = artifact.get("sep", ",")


def overview():
    st.title("О данных и модели")
    st.write("Каждая строка таблицы описывает объект, для которого нужен прогноз.")
    if model is None:
        st.info("Демонстрация без модели. Всем объектам присваивается значение 0.")
        return

    st.subheader(type(model["model"]).__name__)
    st.write("Целевое поле", artifact["target_col"])
    st.write("Классы", artifact["classes"])
    st.metric("Строк в обучающей выборке", artifact["rows"])

    categories = artifact["categories"]
    fields = pd.DataFrame({
        "Поле": features,
        "Тип": ["Категория" if col in categories else "Число" for col in features],
    })
    st.subheader("Входные признаки")
    st.dataframe(fields, hide_index=True)

    st.subheader("Качество на тестовых данных")
    scores = pd.Series(artifact["metrics"], name="Значение")
    st.dataframe(scores.round(4))


def predict(frame):
    if model is None:
        return [0] * len(frame)

    data = frame[features].copy()
    for col in features:
        if col in artifact["categories"]:
            data[col] = data[col].map(str, na_action="ignore").astype(object)
        else:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return model.predict(data)


def forecast():
    st.title("Прогнозирование")
    if model is None:
        st.warning("Демонстрационный режим. Все прогнозы равны нулю.")

    upload = st.file_uploader("Загрузите исходную таблицу CSV", type="csv")
    if upload is None:
        return

    try:
        frame = pd.read_csv(upload, sep=sep)
        st.dataframe(frame.head())
        required = features.copy()
        if artifact.get("id_col"):
            required.append(ID_COL)
        missing = [col for col in required if col not in frame]
        if missing or frame.empty:
            st.error("Проверьте строки и обязательные поля: " + ", ".join(missing))
            return

        ids = frame[ID_COL] if ID_COL in frame else range(1, len(frame) + 1)
        result = pd.DataFrame({ID_COL: ids, PRED_COL: predict(frame)})
    except (ValueError, TypeError) as error:
        st.error(f"Проверьте формат CSV: {error}")
        return

    st.dataframe(result, hide_index=True)
    st.download_button(
        "Скачать прогнозы",
        result.to_csv(index=False, sep=sep).encode("utf-8-sig"),
        file_name="predictions.csv",
        mime="text/csv",
    )


page = st.sidebar.radio("Раздел", ["О данных и модели", "Прогнозирование"])
if page == "О данных и модели":
    overview()
else:
    forecast()
'''

Path('app.py').write_text(app_source, encoding='utf-8')
```

- Проверьте описание полей и метрик.
- Загрузите пример и сопоставьте ключи с прогнозами.
- Проверьте скачанный файл и число строк.

## Оформление демонстрационной презентации

Презентация знакомит аудиторию с назначением сервиса. На ней показывают рабочие экраны и последовательность действий. Результат прогнозирования полезно представить на отдельном слайде. Шаблон презентации — основа для последовательного рассказа. Снимки экранов добавляют после запуска сервиса.

1. Покажите описание данных и выбранную модель.
2. Откройте страницу прогнозирования.
3. Покажите загрузку файла и первые строки.
4. Покажите CSV с идентификатором и прогнозом.

```python
from pptx import Presentation
from pptx.util import Pt

slides = [
    ("О данных и модели", [
        f"Цель: {TARGET_COL}",
        f"Обучающих строк: {len(X_train)}",
        f"Модель: {winner}",
        f"F1 macro: {test_scores[winner]['F1 macro']:.3f}",
    ]),
    ("Прогнозирование", [
        "Откройте вторую страницу приложения",
        f"Входных признаков: {len(FEATURE_COLS)}",
    ]),
    ("Загрузка данных", [
        "Выберите CSV и проверьте названия полей",
        "Покажите первые строки таблицы",
    ]),
    ("Результат", [
        f"Столбцы: {ID_COL or 'id'}, predict",
        "Скачайте CSV и проверьте порядок строк",
    ]),
]

deck = Presentation()
for title, lines in slides:
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.placeholders[1].text_frame
    body.text = "\n".join(lines)
    for paragraph in body.paragraphs:
        paragraph.font.size = Pt(24)

deck.save("presentation.pptx")
```

## Сводный отчёт и упаковка проекта

Завершающий этап объединяет результаты аналитической работы. В отчёте фиксируют исходные условия и принятые решения. Для воспроизведения важно сохранить нужные файлы. Итоговый архив — комплект материалов проекта. Его содержимое проверяют после записи. Отчёт завершают выводами о качестве и применимости модели.

```python
pack([*files, "app.py", "presentation.pptx"])

with ZipFile("data.zip") as archive:
    assert archive.testzip() is None
    print(archive.namelist())
```

- Опишите задачу, источник, очистку и принцип разбиения.
- Приведите основные зависимости, параметры победителя и ошибки на тесте.
- Укажите команду запуска, формат CSV, пример прогноза и состав архива.
