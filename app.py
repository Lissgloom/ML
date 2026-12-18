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
            st.write("Тип модели:", artifact["pipeline"].named_steps["model"].__class__.__name__)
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
                predictions = artifact["pipeline"].predict(df[artifact["feature_columns"]])
            result = pd.DataFrame({ID_COL: identifiers.to_numpy(), PRED_COL: predictions})
            st.dataframe(result, use_container_width=True)
            st.download_button("Скачать прогнозы", result.to_csv(index=False).encode("utf-8-sig"),
                               file_name="predictions.csv", mime="text/csv")
        except Exception as error:
            st.error(f"Не удалось обработать файл: {error}")
