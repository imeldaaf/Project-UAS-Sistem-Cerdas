import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Prediksi Treatment Kesehatan Mental",
    page_icon="🧠",
    layout="wide"
)

@st.cache_resource
def load_artifact():
    return joblib.load("mental_health_model.joblib")

artifact = load_artifact()
model = artifact["model"]
threshold = artifact["threshold"]
feature_columns = artifact["feature_columns"]
feature_options = artifact["feature_options"]
metrics_table = pd.DataFrame(artifact["metrics_table"])
best_scenario = artifact["best_scenario"]

st.title("🧠 Prediksi Kecenderungan Treatment Kesehatan Mental")
st.caption(f"Model terbaik: **{best_scenario}** | Threshold: **{threshold:.2f}**")

tab1, tab2 = st.tabs(["🔮 Prediksi Responden", "📊 Evaluasi Skenario"])

with tab1:
    st.subheader("Masukkan Data Responden")
    user_input = {}

    col1, col2 = st.columns(2)
    for idx, col in enumerate(feature_columns):
        target_col = col1 if idx % 2 == 0 else col2
        meta = feature_options[col]
        with target_col:
            if meta["type"] == "numeric":
                user_input[col] = st.number_input(
                    label=col,
                    min_value=float(meta["min"]),
                    max_value=float(meta["max"]),
                    value=float(meta["default"]),
                    step=1.0
                )
            else:
                opts = meta["options"]
                default_val = meta["default"] if meta["default"] in opts else opts[0]
                user_input[col] = st.selectbox(
                    label=col,
                    options=opts,
                    index=opts.index(default_val)
                )

    if st.button("Prediksi Sekarang", type="primary"):
        input_df = pd.DataFrame([user_input])[feature_columns]
        proba = float(model.predict_proba(input_df)[0, 1])
        pred = int(proba >= threshold)

        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Probabilitas 'Yes'", f"{proba:.2%}")
        c2.metric("Hasil Prediksi", "Yes" if pred == 1 else "No")

        if pred == 1:
            st.warning("Responden diprediksi cenderung mencari/memerlukan treatment kesehatan mental.")
        else:
            st.success("Responden diprediksi tidak cenderung mencari treatment kesehatan mental.")

with tab2:
    st.subheader("Ringkasan Metrik Evaluasi (Data Uji)")
    st.dataframe(metrics_table, use_container_width=True)
