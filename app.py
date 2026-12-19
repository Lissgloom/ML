from pathlib import Path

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
