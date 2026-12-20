# Справочник-шаблон: приложение, презентация и упаковка ML-проекта

Практический конструктор для финального этапа табличного ML-проекта: проверка и загрузка обученной модели (включая безопасную заглушку), пакетный инференс в `.csv`, веб-интерфейс (дашборд), генерация презентации `.pptx` и сборка итогового архива `.zip`.

Все заголовки разделов (`##`) и подразделов (`###`) вынесены в отдельные ячейки — удобно сворачивать ненужные варианты. Берите только те блоки, которые подходят под вашу задачу.

> Запускайте примеры в отдельной рабочей папке. Команда `%%writefile` перезаписывает одноимённые файлы, включая `app.py`. Загружайте модели только из доверенных источников.

## Содержание

1. [Конфигурация, проверка артефакта и модель-заглушка](#1-конфигурация-проверка-артефакта-и-модель-заглушка)
2. [Пакетный инференс и формирование CSV с прогнозами](#2-пакетный-инференс-и-формирование-csv-с-прогнозами)
3. [Веб-приложение (дашборд) для пользователей](#3-веб-приложение-дашборд-для-пользователей)
4. [Автоматическая сборка демонстрационной презентации (.pptx)](#4-автоматическая-сборка-демонстрационной-презентации-pptx)
5. [Упаковка исходного кода и результатов в ZIP-архив](#5-упаковка-исходного-кода-и-результатов-в-zip-архив)
6. [Каркас сводного отчёта и чек-лист проверки](#6-каркас-сводного-отчёта-и-чек-лист-проверки)

## 1. Конфигурация, проверка артефакта и модель-заглушка

**Краткая теория:** для инференса лучше всего загружать единый бинарный файл `artifact`, содержащий готовый `Pipeline` (препроцессор + модель) и метаданные (`feature_cols`, `id_col`, `classes`). Если бинарного файла ещё нет (например, нужно сначала собрать и показать интерфейс), используют **константную модель-заглушку** с тем же методом `.predict(X)`.

| Ситуация | Какой вариант брать |
|---|---|
| Есть обученная модель (`joblib` или `pickle`) | **Вариант 1А** |
| Модели ещё нет — нужна рабочая константная заглушка для интерфейса | **Вариант 1Б** |
| Нужен тестовый `.csv` для быстрой проверки загрузки в дашборд | **Блок 1В** |

### Базовые настройки и пути

*Задаём общие имена файлов и колонок в одном месте — потом их легко перенести в `app.py`.*

```python
import json
import pickle
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import joblib
import numpy as np
import pandas as pd

# Основные настройки (подставьте свои имена под проект)
MODEL_PATH = Path("best_model.joblib")     # или Path("best_model.pkl")
META_PATH = Path("model_info.json")        # опциональный JSON с описанием данных и метрик
ID_COL = "record_id"                       # колонка уникального идентификатора
PRED_COL = "predict"                       # имя выходной колонки с прогнозом
DEFAULT_SEP = ","                          # разделитель входного CSV: ",", ";", "\t", "$"
FALLBACK_VALUE = "default_class"           # константа для заглушки (или 0.0 для регрессии)
```

### Вариант 1А — Загрузка сохранённой модели (`joblib` / `pickle`) и осмотр состава

*Поддерживает оба сценария: если сохранён словарь `artifact = {'pipeline': ...}` или сразу «голый» `Pipeline` / модель.*

```python
def load_model_bundle(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")

    if model_path.suffix == ".pkl":
        with open(model_path, "rb") as f:
            obj = pickle.load(f)
    else:
        obj = joblib.load(model_path)

    # Унифицируем формат: всегда возвращаем словарь с ключом 'pipeline'
    if isinstance(obj, dict) and "pipeline" in obj:
        return obj
    return {
        "pipeline": obj,
        "feature_cols": list(getattr(obj, "feature_names_in_", [])),
        "id_col": ID_COL,
    }


# Пример проверки (выполните, когда файл модели лежит рядом):
if MODEL_PATH.exists():
    bundle = load_model_bundle(MODEL_PATH)
    print("Модель загружена:", type(bundle["pipeline"]).__name__)
    print("Ожидаемые признаки:", bundle.get("feature_cols"))
else:
    print("Файл модели пока отсутствует — используйте Вариант 1Б (заглушка).")
```

### Вариант 1Б — Константная модель-заглушка (если обученной модели нет)

*Полностью совместима с интерфейсом `scikit-learn` (`.predict(X)`), может сохраняться в `.joblib` и использоваться для отладки приложения.*

```python
class ConstantFallbackModel:
    """Простая константная модель-заглушка с интерфейсом scikit-learn."""

    def __init__(self, constant_value="class_0"):
        self.constant_value = constant_value
        self.classes_ = np.array([constant_value])

    def predict(self, X):
        return np.full(len(X), self.constant_value, dtype=object)


# Быстрая проверка заглушки (при желании можно сохранить в best_model.joblib)
dummy_bundle = {
    "pipeline": ConstantFallbackModel(FALLBACK_VALUE),
    "feature_cols": [],
    "id_col": ID_COL,
}
print("Тест заглушки:", dummy_bundle["pipeline"].predict(pd.DataFrame({"a": [1, 2, 3]})))
```

### Блок 1В — Сохранение метаданных модели (`model_info.json`) и тестового CSV

*Удобно выгрузить описание датасета и метрики в JSON, чтобы веб-приложение подхватывало их автоматически без ручного редактирования кода.*

```python
model_info = {
    "project_title": "Сервис прогнозирования на основе машинного обучения",
    "dataset_summary": "Табличный набор данных с числовыми и категориальными признаками.",
    "n_rows": 4000,
    "n_features": 10,
    "model_name": "HistGradientBoosting / RandomForest",
    "model_mechanism": (
        "Ансамблевый алгоритм на базе деревьев решений, обрабатывающий входные признаки "
        "через единый конвейер предобработки (импутация, кодирование, масштабирование)."
    ),
    "metrics": {
        "F1_macro": 0.89,
        "Balanced_Accuracy": 0.90,
    },
}

META_PATH.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")
print("Сохранены метаданные:", META_PATH)

# Пример генерации небольшого CSV для проверки работы дашборда
sample_input = pd.DataFrame({
    ID_COL: [f"user_{i:03d}" for i in range(1, 6)],
    "feature_1": [10.5, 14.2, 8.1, 12.0, 9.7],
    "feature_2": [0.42, -0.15, 1.03, 0.05, -0.64],
    "category_1": ["A", "B", "A", "C", "B"],
})
sample_input.to_csv("sample_input.csv", index=False)
print("Создан тестовый входной файл: sample_input.csv")
```

## 2. Пакетный инференс и формирование CSV с прогнозами

**Краткая теория:** входной файл от пользователя может содержать лишние колонки, другой порядок столбцов или не содержать `ID_COL`. Функция инференса должна:
1. Аккуратно извлечь `ID_COL` (или использовать индекс строк, если колонки нет).
2. Выбрать нужные `feature_cols` в правильном порядке (и подсветить, если каких-то колонок не хватает).
3. Вернуть чистую таблицу строго с нужной сигнатурой (`ID_COL`, `PRED_COL`) и сохранить её в `.csv`.

| Задача | Какой вариант брать |
|---|---|
| Классификация (строгий 2-колоночный CSV + опционально вероятности) | **Вариант 2А** |
| Регрессия (числовой прогноз с округлением) | **Вариант 2Б** |

### Вариант 2А — Универсальная функция инференса (классификация / заглушка)

*Гарантирует выходную таблицу строго из двух колонок `[id_col, pred_col]` без лишнего индекса.*

```python
def build_predictions(
    df_raw: pd.DataFrame,
    bundle: dict,
    id_col: str = ID_COL,
    pred_col: str = PRED_COL,
) -> pd.DataFrame:
    model = bundle["pipeline"]
    feature_cols = bundle.get("feature_cols") or []

    # 1. Извлекаем идентификатор объекта
    if id_col and id_col in df_raw.columns:
        ids = df_raw[id_col].values
    else:
        ids = np.arange(len(df_raw))

    # 2. Подбираем входные признаки в нужном порядке
    if feature_cols:
        missing = [c for c in feature_cols if c not in df_raw.columns]
        if missing:
            raise ValueError(f"Во входном файле не хватает колонок: {missing}")
        X_infer = df_raw[feature_cols].copy()
    else:
        drop_cols = [c for c in [id_col, bundle.get("target_col")] if c in df_raw.columns]
        X_infer = df_raw.drop(columns=drop_cols, errors="ignore")

    # 3. Получаем прогнозы и собираем итоговую таблицу
    preds = model.predict(X_infer)
    return pd.DataFrame({
        id_col or "id": ids,
        pred_col: preds,
    })


# Проверка на sample_input.csv с заглушкой
test_in = pd.read_csv("sample_input.csv")
pred_df = build_predictions(test_in, dummy_bundle, id_col=ID_COL, pred_col=PRED_COL)
pred_df.to_csv("predictions_sample.csv", index=False)
print(pred_df)
```

### Вариант 2Б — Инференс для регрессии (с округлением и защитой от отрицательных значений)

*То же самое для числовой цели: можно округлить до `ndigits` знаков и при необходимости обрезать снизу нулём.*

```python
def build_regression_predictions(
    df_raw: pd.DataFrame,
    bundle: dict,
    id_col: str = ID_COL,
    pred_col: str = PRED_COL,
    ndigits: int = 2,
    clip_zero: bool = False,
) -> pd.DataFrame:
    result = build_predictions(df_raw, bundle, id_col=id_col, pred_col=pred_col)
    vals = pd.to_numeric(result[pred_col], errors="coerce")
    if clip_zero:
        vals = vals.clip(lower=0)
    result[pred_col] = vals.round(ndigits)
    return result
```

## 3. Веб-приложение (дашборд) для пользователей

**Краткая теория:** для быстрого запуска интерактивного ML-дашборда на Python стандартным инструментом является **Streamlit** (`pip install streamlit`). Приложение запускается из терминала командой `streamlit run app.py` и открывается в браузере.

| Ситуация | Какой вариант брать |
|---|---|
| Нужен полноценный аккуратный дашборд с обзором, пакетным CSV, графиком и ручным тестом | **Вариант 3А — Полный `app.py` (Streamlit)** |
| Нужно максимально быстро переписать минимальный 2-страничный дашборд руками | **Вариант 3Б — Компактный `app_minimal.py` (~75 строк)** |
| Нужно запустить веб-интерфейс прямо внутри ноутбука / альтернатива Streamlit | **Вариант 3В — Мини-приложение на Gradio** |

> *Подсказка:* ячейки с `%%writefile ...` при запуске сразу сохраняют `.py`-файл на диск, а при просмотре на GitHub сохраняют нормальную подсветку Python-синтаксиса.

### Вариант 3А — Полноценный автономный дашборд (`app.py` на Streamlit)

*Полностью автономный файл без внешних локальных импортов. Внутри: боковое меню, экран информации о данных и модели, страница пакетной загрузки CSV (с выбором разделителя, превью, безопасным fallback на заглушку, графиком распределения прогнозов и кнопкой скачивания `.csv`) + опциональный ручной ввод.*

```python
%%writefile app.py
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# НАСТРОЙКИ ПРИЛОЖЕНИЯ (поменяйте под свою задачу)
# =============================================================================
APP_TITLE = "Аналитическая система прогнозирования"
MODEL_PATH = Path("best_model.joblib")   # путь к сохранённой модели (.joblib или .pkl)
META_PATH = Path("model_info.json")      # опциональный JSON с описанием и метриками
ID_COL = "record_id"                     # имя колонки идентификатора в CSV
PRED_COL = "predict"                     # имя выходной колонки с предсказанием
FALLBACK_LABEL = "baseline_class"        # константа, если файл модели не найден

# Описание по умолчанию (если model_info.json не создан)
DEFAULT_INFO = {
    "dataset_summary": (
        "Набор табличных наблюдений, прошедший очистку от пропусков, выбросов и дубликатов "
        "с последующим кодированием категорий и масштабированием числовых признаков."
    ),
    "model_name": "Ансамблевый классификатор / регрессор (scikit-learn Pipeline)",
    "model_mechanism": (
        "Данные проходят через единый Pipeline: заполнение пропусков по статистикам обучения, "
        "кодирование категориальных признаков, масштабирование чисел и итоговый алгоритм ML."
    ),
    "features": [
        ("record_id", "Уникальный идентификатор объекта (не подаётся в модель)"),
        ("feature_1", "Числовой признак (пример — замените на свои поля)"),
        ("category_1", "Категориальный признак (пример — замените на свои поля)"),
    ],
    "metrics": {"F1_macro": "—", "Accuracy": "—"},
}


class FallbackConstantModel:
    """Константная заглушка на случай отсутствия обученного бинарного файла."""

    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value, dtype=object)


@st.cache_resource
def load_bundle(path: Path):
    if not path.exists():
        return {
            "pipeline": FallbackConstantModel(FALLBACK_LABEL),
            "feature_cols": [],
            "id_col": ID_COL,
            "is_fallback": True,
        }

    if path.suffix == ".pkl":
        with open(path, "rb") as f:
            obj = pickle.load(f)
    else:
        obj = joblib.load(path)

    if isinstance(obj, dict) and "pipeline" in obj:
        obj["is_fallback"] = False
        return obj

    return {
        "pipeline": obj,
        "feature_cols": list(getattr(obj, "feature_names_in_", [])),
        "id_col": ID_COL,
        "is_fallback": False,
    }


def load_metadata(path: Path) -> dict:
    info = dict(DEFAULT_INFO)
    if path.exists():
        info.update(json.loads(path.read_text(encoding="utf-8")))
    return info


def run_inference(df_raw: pd.DataFrame, bundle: dict, id_col: str) -> pd.DataFrame:
    model = bundle["pipeline"]
    feature_cols = bundle.get("feature_cols") or []

    ids = df_raw[id_col].values if id_col in df_raw.columns else np.arange(len(df_raw))

    if feature_cols:
        missing = [c for c in feature_cols if c not in df_raw.columns]
        if missing:
            raise ValueError(f"В загруженном файле отсутствуют обязательные поля: {missing}")
        X_in = df_raw[feature_cols].copy()
    else:
        drop_cols = [c for c in [id_col, bundle.get("target_col")] if c in df_raw.columns]
        X_in = df_raw.drop(columns=drop_cols, errors="ignore")

    preds = model.predict(X_in)
    return pd.DataFrame({id_col: ids, PRED_COL: preds})


# =============================================================================
# ИНТЕРФЕЙС STREAMLIT
# =============================================================================
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.sidebar.title("Навигация")
page = st.sidebar.radio(
    "Выберите раздел:",
    ["О данных и модели", "Прогнозирование по файлу", "Тест одной записи"],
)

bundle = load_bundle(MODEL_PATH)
meta = load_metadata(META_PATH)
active_id_col = bundle.get("id_col") or ID_COL

# --- СТРАНИЦА 1: О ДАННЫХ И МОДЕЛИ ---
if page == "О данных и модели":
    st.title(APP_TITLE)
    st.markdown("### Информация об исходном наборе данных")
    st.write(meta["dataset_summary"])

    feat_rows = meta.get("features", [])
    if feat_rows:
        st.dataframe(
            pd.DataFrame(feat_rows, columns=["Признак", "Описание"]),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("### Механизм работы выбранной модели")
    st.info(f"**Модель:** {meta['model_name']}\n\n{meta['model_mechanism']}")

    metrics_dict = meta.get("metrics") or {}
    if metrics_dict:
        st.markdown("### Показатели качества на тестовой выборке")
        cols = st.columns(len(metrics_dict))
        for col_ui, (m_name, m_val) in zip(cols, metrics_dict.items()):
            col_ui.metric(label=m_name, value=str(m_val))

    if bundle["is_fallback"]:
        st.warning("Бинарный файл модели не найден — активна константная модель-заглушка.")
    else:
        st.success(f"Модель успешно загружена из `{MODEL_PATH.name}`.")

# --- СТРАНИЦА 2: ПАКЕТНОЕ ПРОГНОЗИРОВАНИЕ ---
elif page == "Прогнозирование по файлу":
    st.title("Получение прогноза по файлу")

    if bundle["is_fallback"]:
        st.warning("Используется константная модель-заглушка (файл обученной модели не найден).")

    col1, col2 = st.columns(2)
    sep_label = col1.selectbox("Разделитель колонок CSV:", [",", ";", "$", "\t"], index=0)
    sep_char = "\t" if sep_label == "\t" else sep_label
    id_override = col2.text_input("Имя колонки идентификатора:", value=active_id_col)

    uploaded = st.file_uploader("Загрузите файл с данными (.csv)", type=["csv"])

    if uploaded is not None:
        df_input = pd.read_csv(uploaded, sep=sep_char)
        st.subheader("Предпросмотр загруженных данных")
        st.write(f"Строк: **{len(df_input)}**, столбцов: **{df_input.shape[1]}**")
        st.dataframe(df_input.head(10), use_container_width=True)

        if st.button("Сформировать прогноз", type="primary"):
            try:
                result_df = run_inference(df_input, bundle, id_col=id_override)
                st.subheader("Результат прогнозирования")
                st.dataframe(result_df.head(20), use_container_width=True)

                # Краткая сводка по прогнозам
                if result_df[PRED_COL].dtype == "object" or result_df[PRED_COL].nunique() <= 15:
                    st.bar_chart(result_df[PRED_COL].value_counts())

                csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Скачать результат (.csv)",
                    data=csv_bytes,
                    file_name="predictions.csv",
                    mime="text/csv",
                )
            except Exception as err:
                st.error(f"Ошибка при формировании прогноза: {err}")

# --- СТРАНИЦА 3: РУЧНОЙ ВВОД ОДНОЙ ЗАПИСИ ---
else:
    st.title("Быстрая проверка на одной записи")
    feature_cols = bundle.get("feature_cols") or ["feature_1", "feature_2"]

    with st.form("single_record_form"):
        rec_id = st.text_input(f"Значение {active_id_col}", value="test_001")
        row_data = {active_id_col: rec_id}
        for feat in feature_cols:
            row_data[feat] = st.number_input(f"{feat}", value=0.0)
        submitted = st.form_submit_button("Предсказать")

    if submitted:
        one_df = pd.DataFrame([row_data])
        res = run_inference(one_df, bundle, id_col=active_id_col)
        st.success(f"Прогноз модели (`{PRED_COL}`): **{res[PRED_COL].iloc[0]}**")
```

### Вариант 3Б — Компактный 2-страничный дашборд (`app_minimal.py`, ~75 строк)

*Максимально лаконичная версия без лишнего кода — удобно быстро переписать руками за 5–10 минут.*

```python
%%writefile app_minimal.py
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("best_model.joblib")
ID_COL = "record_id"
PRED_COL = "predict"
FALLBACK_VAL = "default_class"


def get_model():
    if MODEL_PATH.exists():
        obj = joblib.load(MODEL_PATH)
        if isinstance(obj, dict) and "pipeline" in obj:
            return obj["pipeline"], obj.get("feature_cols", []), False
        return obj, list(getattr(obj, "feature_names_in_", [])), False
    return None, [], True


st.set_page_config(page_title="ML-дашборд", layout="centered")
page = st.sidebar.radio("Меню", ["О данных и модели", "Прогнозирование"])
model, feature_cols, is_dummy = get_model()

if page == "О данных и модели":
    st.title("Сервис прогнозирования")
    st.subheader("Исходный набор данных")
    st.write("Краткое описание предметной области, количества объектов и ключевых признаков.")
    st.subheader("Выбранная модель машинного обучения")
    st.write("Описание алгоритма, шагов предобработки и итоговых метрик на тестовой выборке.")
    if is_dummy:
        st.info("Модель не найдена — используется константная заглушка.")
else:
    st.title("Прогнозирование по CSV-файлу")
    sep = st.selectbox("Разделитель CSV", [",", ";", "$", "\t"])
    file = st.file_uploader("Загрузите CSV с входными данными", type=["csv"])

    if file is not None:
        df = pd.read_csv(file, sep=sep)
        st.dataframe(df.head())

        if st.button("Получить прогноз"):
            ids = df[ID_COL].values if ID_COL in df.columns else np.arange(len(df))
            if is_dummy:
                preds = np.full(len(df), FALLBACK_VAL)
            else:
                X = df[feature_cols] if feature_cols else df.drop(columns=[ID_COL], errors="ignore")
                preds = model.predict(X)

            out = pd.DataFrame({ID_COL: ids, PRED_COL: preds})
            st.dataframe(out.head(15))
            st.download_button(
                "Скачать CSV с прогнозами",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
            )
```

### Запуск Streamlit-приложения

*Команда запускается из терминала в папке, где лежит `app.py` (рядом с `best_model.joblib`).*

```python
# В терминале выполните:
#   pip install streamlit joblib pandas
#   streamlit run app.py
#
# Для запуска компактной версии:
#   streamlit run app_minimal.py
print("Готово к запуску: streamlit run app.py")
```

### Вариант 3В (альтернатива) — Быстрый интерфейс на Gradio

*Удобно, если нужно поднять веб-форму с загрузкой CSV и выдачей файла прямо из ячейки Jupyter без отдельного терминала (`pip install gradio`).*

```python
# Требуется: pip install gradio
# import gradio as gr
#
# def gradio_predict(csv_file):
#     df_in = pd.read_csv(csv_file.name, sep=DEFAULT_SEP)
#     out_df = build_predictions(df_in, dummy_bundle, id_col=ID_COL, pred_col=PRED_COL)
#     out_path = "gradio_predictions.csv"
#     out_df.to_csv(out_path, index=False)
#     return out_df.head(10), out_path
#
# demo = gr.Interface(
#     fn=gradio_predict,
#     inputs=gr.File(label="Загрузите CSV"),
#     outputs=[gr.Dataframe(label="Превью прогноза"), gr.File(label="Скачать CSV")],
#     title="ML-сервис прогнозирования",
#     description="Описание набора данных и механизма работы модели.",
# )
# demo.launch()
print("Шаблон Gradio готов (раскомментируйте при наличии библиотеки gradio).")
```

## 4. Автоматическая сборка демонстрационной презентации (.pptx)

**Краткая теория:** библиотека `python-pptx` (`pip install python-pptx`) позволяет за секунды собрать чистую широкоформатную презентацию (16:9) из готовых скриншотов интерфейса и итоговых файлов. Если какой-то скриншот ещё не сделан, скрипт автоматически рисует аккуратную рамку-плейсхолдер, куда картинку можно просто перетащить в PowerPoint.

| Ситуация | Какой вариант брать |
|---|---|
| Нужен структурированный скрипт с настройкой слайдов, описаниями и авто-масштабированием картинок | **Вариант 4А — Универсальный `make_presentation.py`** |
| Нужно максимально коротко собрать 4 слайда со скриншотами | **Вариант 4Б — Короткий скрипт на 30 строк** |

### Вариант 4А — Универсальный генератор презентации (`make_presentation.py`)

*Автоматически вставляет скриншоты с сохранением пропорций, а если файла изображения пока нет — ставит аккуратную рамку с подсказкой.*

```python
%%writefile make_presentation.py
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

OUTPUT_PPTX = Path("demo_presentation.pptx")

# Настройте список слайдов: (заголовок, подпись/пояснение, путь к скриншоту)
SLIDES_CONFIG = [
    (
        "Обзор данных и модели",
        "Главный экран приложения: характеристика датасета, признаков и алгоритма ML.",
        "screenshots/01_overview.png",
    ),
    (
        "Экран прогнозирования",
        "Интерфейс работы пользователя: выбор параметров чтения CSV и панель запуска.",
        "screenshots/02_predict_page.png",
    ),
    (
        "Загрузка входного файла",
        "Выбор пользовательского CSV-файла и предварительный просмотр таблицы.",
        "screenshots/03_file_upload.png",
    ),
    (
        "Итоговый файл с предсказаниями",
        "Сформированная выгрузка CSV с колонками идентификатора и прогноза модели.",
        "screenshots/04_predictions_file.png",
    ),
]


def add_demo_slide(prs: Presentation, title: str, caption: str, img_path: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # пустой макет

    # Верхняя полоса заголовка
    header = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(1.1)
    )
    header.fill.solid()
    header.fill.fore_color.rgb = RGBColor(30, 58, 95)
    header.line.fill.background()

    tf = header.text_frame
    tf.margin_left = Inches(0.6)
    tf.margin_top = Inches(0.22)
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)

    # Поясняющая строка под заголовком
    cap_box = slide.shapes.add_textbox(Inches(0.6), Inches(1.25), Inches(12.1), Inches(0.55))
    cp = cap_box.text_frame.paragraphs[0]
    cp.text = caption
    cp.font.size = Pt(15)
    cp.font.color.rgb = RGBColor(65, 75, 90)

    # Зона изображения (или аккуратный плейсхолдер, если скриншот ещё не сохранён)
    left, top, max_w, max_h = Inches(0.8), Inches(1.95), Inches(11.7), Inches(5.1)
    img_file = Path(img_path)

    if img_file.exists():
        pic = slide.shapes.add_picture(str(img_file), left, top)
        scale = min(max_w / pic.width, max_h / pic.height)
        pic.width = int(pic.width * scale)
        pic.height = int(pic.height * scale)
        pic.left = int(left + (max_w - pic.width) / 2)
        pic.top = int(top + (max_h - pic.height) / 2)
    else:
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, max_w, max_h)
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(242, 245, 249)
        box.line.color.rgb = RGBColor(160, 175, 195)
        bp = box.text_frame.paragraphs[0]
        bp.text = f"Вставьте скриншот: {img_path}"
        bp.alignment = PP_ALIGN.CENTER
        bp.font.size = Pt(18)
        bp.font.color.rgb = RGBColor(110, 125, 145)


def build_deck(slides_cfg, output_path: Path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    for title, caption, img_path in slides_cfg:
        add_demo_slide(prs, title, caption, img_path)

    prs.save(str(output_path))
    print(f"Презентация сохранена: {output_path} (слайдов: {len(prs.slides)})")


if __name__ == "__main__":
    build_deck(SLIDES_CONFIG, OUTPUT_PPTX)
```

### Вариант 4Б — Короткий скрипт сборки 4 слайдов (минимальный код)

*Самый короткий вариант: создаёт презентацию и вставляет готовые PNG-скриншоты, если они лежат в указанных путях.*

```python
# Требуется: pip install python-pptx
# from pptx import Presentation
# from pptx.util import Inches
#
# prs = Presentation()
# prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
#
# slides = [
#     ("1. Главный экран: данные и модель", "screen_1.png"),
#     ("2. Страница прогнозирования", "screen_2.png"),
#     ("3. Загрузка пользовательского файла", "screen_3.png"),
#     ("4. Файл с предсказаниями модели", "screen_4.png"),
# ]
#
# for heading, img in slides:
#     slide = prs.slides.add_slide(prs.slide_layouts[5])  # макет "Только заголовок"
#     slide.shapes.title.text = heading
#     if Path(img).exists():
#         slide.shapes.add_picture(img, Inches(1.0), Inches(1.7), height=Inches(5.2))
#
# prs.save("demo_short.pptx")
# print("Готово: demo_short.pptx")
print("Короткий шаблон презентации готов (раскомментируйте после pip install python-pptx).")
```

## 5. Упаковка исходного кода и результатов в ZIP-архив

**Краткая теория:** перед сдачей проекта важно упаковать все требуемые файлы (код приложения, презентацию, при необходимости модель и таблицы) в один архив и **программно проверить его оглавление**, чтобы случайно не сдать пустой архив или временный кэш (`__pycache__`, `.venv`).

| Ситуация | Какой вариант брать |
|---|---|
| Нужно упаковать конкретный список файлов | **Вариант 5А — Списком файлов** |
| Нужно упаковать целую папку проекта без служебного мусора | **Вариант 5Б — Рекурсивная упаковка папки** |
| Проверка содержимого уже собранного архива | **Блок 5В — Аудит ZIP** |

### Вариант 5А — Упаковка выбранных файлов в ZIP-архив

*Добавляет только существующие файлы, предупреждает о пропущенных и выводит размер каждого файла внутри архива.*

```python
ARCHIVE_NAME = Path("project_results.zip")  # поменяйте имя архива под требования
FILES_TO_PACK = [
    "app.py",
    "demo_presentation.pptx",
    "model_info.json",
    "predictions_sample.csv",
    # "best_model.joblib",
    # "requirements.txt",
]

missing_files = [f for f in FILES_TO_PACK if not Path(f).exists()]
if missing_files:
    print("Внимание, эти файлы пока не найдены и пропущены:", missing_files)

with ZipFile(ARCHIVE_NAME, "w", compression=ZIP_DEFLATED) as zf:
    for file_name in FILES_TO_PACK:
        p = Path(file_name)
        if p.exists():
            zf.write(p, arcname=p.name)

print(f"Архив собран: {ARCHIVE_NAME}")
```

### Вариант 5Б — Упаковка целой папки проекта (без служебного мусора)

*Удобно, если приложение разбито на несколько файлов и подпапок (например, `app/`, `assets/`).*

```python
SKIP_PARTS = {"__pycache__", ".git", ".venv", "venv", ".ipynb_checkpoints", ".pytest_cache"}


def pack_directory(source_dir: Path, archive_path: Path):
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as zf:
        for item in sorted(source_dir.rglob("*")):
            if item.is_dir() or any(part in SKIP_PARTS for part in item.parts):
                continue
            if item.resolve() == archive_path.resolve():
                continue
            zf.write(item, arcname=item.relative_to(source_dir))


# Пример вызова:
# pack_directory(Path("my_app_dir"), Path("project_results.zip"))
print("Функция pack_directory готова.")
```

### Блок 5В — Проверка целостности и состава ZIP-архива

*Проверяет архив через `testzip()` (должно быть `None`) и печатает все файлы с размерами.*

```python
if ARCHIVE_NAME.exists():
    with ZipFile(ARCHIVE_NAME, "r") as zf:
        bad_file = zf.testzip()
        assert bad_file is None, f"Повреждённый файл в архиве: {bad_file}"
        print(f"Архив {ARCHIVE_NAME.name} исправен. Состав ({len(zf.infolist())} файлов):")
        for info in zf.infolist():
            print(f"  - {info.filename:30s} | {info.file_size:>8d} байт")
```

## 6. Каркас сводного отчёта и чек-лист проверки

Ниже — чистая структура финальных выводов по всему проекту (можно скопировать в заключительную Markdown-ячейку рабочего ноутбука и подставить свои числа).

### Шаблон сводного отчёта по итогам работы

**1. Подготовка и предобработка данных**
- Исходный набор: `[число строк × число столбцов]`, целевая переменная — `[TARGET_COL]`.
- Принцип разбиения на `train`/`test`: `[способ и пропорция]`, обоснование — `[почему выбран именно он]`.
- Выполненные преобразования: фильтрация `[если была]`, обработка пропусков (`[метод]`), выбросов (`[метод/обоснование]`), кодирование (`[метод]`) и масштабирование (`[скейлер]`).

**2. Анализ зависимостей и моделирование**
- Связи входных признаков (`X ↔ X`): `[ключевые коррелированные пары и выводы по VIF]`.
- Наиболее значимые признаки для цели (`X ↔ y`): `[топ-3–5 признаков и на основании каких критериев выделены]`.
- Рассмотренные модели и кросс-валидация: `[список моделей + схема CV + метод подбора гиперпараметров]`.
- Победитель и качество на отложенной выборке: `[имя модели]`, ключевые метрики — `[значения]`, сравнение с `Dummy` и контроль переобучения (`Train` vs `Test`).

**3. Программный продукт и демонстрация**
- Разработано интерактивное веб-приложение (`app.py` на `Streamlit`) со страницей описания данных/модели и страницей пакетного прогнозирования с выгрузкой `.csv` со столбцами `[ID_COL, predict]`.
- Подготовлена демонстрационная презентация (`demo_presentation.pptx`) со скриншотами всех ключевых этапов работы сервиса.
- Сформирован итоговый архив `[имя архива]`, включающий: `[перечислить файлы]`.

### Чек-лист перед финальной упаковкой

1. В `app.py` проверены точные имена `MODEL_PATH`, `ID_COL` и `PRED_COL = "predict"` (и разделитель входного CSV).
2. Приложение реально запускается (`streamlit run app.py`), обе страницы открываются без ошибок, кнопка скачивания отдаёт валидный `.csv`.
3. Если обученной модели нет, заглушка корректно отрабатывает и формирует `.csv` той же сигнатуры.
4. Скриншоты чёткие, вставлены в `.pptx`, на последнем слайде виден именно итоговый `.csv` с двумя нужными колонками.
5. Итоговый `.zip` проверен через `Блок 5В`: внутри лежат актуальные исходники и презентация, нет пустых файлов и служебного кэша.
