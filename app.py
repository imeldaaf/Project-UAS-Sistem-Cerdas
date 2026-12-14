import streamlit as st
import pandas as pd
import joblib

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="MindCare Tech - Prediksi Kesehatan Mental",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS (Gaya Modern Cerah & Toska Lembut)
st.markdown("""
<style>
    .stApp {
        background-color: #F4F9F9;
        color: #1E293B;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #4ABDAC 0%, #369B8C 100%);
        color: white;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    .card {
        background-color: #FFFFFF;
        padding: 22px;
        border-radius: 18px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.04);
        margin-bottom: 18px;
        border: 1px solid #E2ECEB;
    }
    .hero-card {
        background: linear-gradient(135deg, #4ABDAC 0%, #6ED3C5 100%);
        color: white;
        padding: 24px;
        border-radius: 20px;
        box-shadow: 0 6px 18px rgba(74, 189, 172, 0.25);
        margin-bottom: 20px;
    }
    div.stButton > button {
        background-color: #4ABDAC;
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.5rem;
        font-weight: 600;
        width: 100%;
        transition: 0.2s;
    }
    div.stButton > button:hover {
        background-color: #369B8C;
        color: white;
    }
    label, .stSelectbox label, .stNumberInput label {
        color: #1E293B !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

# 3. Load Model Bundle
@st.cache_resource
def load_bundle():
    return joblib.load("mental_health_model.joblib")

bundle = load_bundle()
model = bundle["model"] if isinstance(bundle, dict) else bundle
feature_columns = bundle.get("feature_columns", None) if isinstance(bundle, dict) else None
threshold = bundle.get("threshold", 0.50) if isinstance(bundle, dict) else 0.50
eval_df = bundle.get("evaluation_results", None) if isinstance(bundle, dict) else None
if eval_df is None and isinstance(bundle, dict) and "metrics_table" in bundle:
    eval_df = pd.DataFrame(bundle["metrics_table"])

# 4. Sidebar Navigasi
with st.sidebar:
    st.markdown("## 🧠 MindCare Tech")
    st.caption("Sistem Pendukung Keputusan Kesehatan Mental Pekerja")
    st.markdown("---")
    menu = st.radio(
        "Menu Navigasi",
        ["📋 Cek Kecenderungan", "📊 Performa Model", "ℹ️ Panduan Singkat"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("**Model Aktif:**")
    st.caption("Skenario 2: Ensemble + SMOTE")

# =========================================================
# HALAMAN 1: CEK KECENDERUNGAN (8 PERTANYAAN INTI SAJA)
# =========================================================
if menu == "📋 Cek Kecenderungan":
    st.markdown("""
    <div class="hero-card">
        <h2 style="margin:0; color:white;">Cek Kecenderungan Mencari Bantuan Kesehatan Mental</h2>
        <p style="margin:6px 0 0 0; opacity:0.95;">
            Isi 8 pertanyaan singkat di bawah ini untuk melihat kecenderungan mencari layanan/perawatan kesehatan mental.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_form, col_result = st.columns([1.35, 1], gap="large")

    with col_form:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📝 Data Singkat Responden")
        st.caption("Disusun dalam Bahasa Indonesia agar mudah diisi.")

        c1, c2 = st.columns(2)
        with c1:
            usia = st.number_input("1. Usia saat ini (tahun)", min_value=18, max_value=70, value=31, step=1)
            riwayat_keluarga = st.selectbox(
                "2. Ada riwayat gangguan mental di keluarga?",
                ["Tidak", "Ya"]
            )
            ganggu_kerja = st.selectbox(
                "3. Seberapa sering kondisi mental mengganggu pekerjaan?",
                ["Tidak pernah / Tidak relevan", "Jarang", "Kadang-kadang", "Sering"]
            )
            tunjangan = st.selectbox(
                "4. Kantor menyediakan fasilitas/tunjangan kesehatan mental?",
                ["Tidak tahu", "Tidak ada", "Ya, ada"]
            )

        with c2:
            gender_id = st.selectbox(
                "5. Jenis kelamin",
                ["Laki-laki", "Perempuan", "Lainnya"]
            )
            tahu_layanan = st.selectbox(
                "6. Tahu opsi layanan konseling yang disediakan kantor?",
                ["Tidak", "Tidak yakin", "Ya"]
            )
            program_sehat = st.selectbox(
                "7. Ada program edukasi kesehatan mental di tempat kerja?",
                ["Tidak tahu", "Tidak", "Ya"]
            )
            diskusi_atasan = st.selectbox(
                "8. Nyaman berdiskusi dengan atasan soal kesehatan mental?",
                ["Tidak", "Sebagian / Ragu-ragu", "Ya"]
            )

        st.markdown("<br>", unsafe_allow_html=True)
        prediksi_btn = st.button("🔍 Lihat Hasil Analisis")
        st.markdown('</div>', unsafe_allow_html=True)

    map_ya_tidak = {"Tidak": "No", "Ya": "Yes"}
    map_ganggu = {
        "Tidak pernah / Tidak relevan": "Never",
        "Jarang": "Rarely",
        "Kadang-kadang": "Sometimes",
        "Sering": "Often"
    }
    map_tunjangan = {"Tidak tahu": "Don't know", "Tidak ada": "No", "Ya, ada": "Yes"}
    map_gender = {"Laki-laki": "male", "Perempuan": "female", "Lainnya": "other"}
    map_layanan = {"Tidak": "No", "Tidak yakin": "Not sure", "Ya": "Yes"}
    map_program = {"Tidak tahu": "Don't know", "Tidak": "No", "Ya": "Yes"}
    map_atasan = {"Tidak": "No", "Sebagian / Ragu-ragu": "Some of them", "Ya": "Yes"}

    raw_input = {
        "age": float(usia),
        "gender": map_gender[gender_id],
        "country": "United States",
        "self_employed": "No",
        "family_history": map_ya_tidak[riwayat_keluarga],
        "work_interfere": map_ganggu[ganggu_kerja],
        "no_employees": "26-100",
        "remote_work": "No",
        "tech_company": "Yes",
        "benefits": map_tunjangan[tunjangan],
        "care_options": map_layanan[tahu_layanan],
        "wellness_program": map_program[program_sehat],
        "seek_help": "Don't know",
        "anonymity": "Don't know",
        "leave": "Don't know",
        "mental_health_consequence": "No",
        "phys_health_consequence": "No",
        "coworkers": "Some of them",
        "supervisor": map_atasan[diskusi_atasan],
        "mental_health_interview": "No",
        "phys_health_interview": "Maybe",
        "mental_vs_physical": "Don't know",
        "obs_consequence": "No"
    }

    with col_result:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("🎯 Hasil Prediksi")

        if prediksi_btn:
            df_input = pd.DataFrame([raw_input])
            if feature_columns is not None:
                df_input = df_input[feature_columns]

            prob_yes = float(model.predict_proba(df_input)[0][1])
            hasil_ya = prob_yes >= threshold

            st.metric(
                label="Probabilitas 'Yes' (Kecenderungan Mencari Bantuan)",
                value=f"{prob_yes * 100:.2f}%"
            )
            st.progress(min(max(prob_yes, 0.0), 1.0))

            if hasil_ya:
                st.warning("**Hasil Prediksi: Yes**")
                st.write(
                    "Responden diprediksi cenderung mencari treatment atau bantuan kesehatan mental."
                )
            else:
                st.success("**Hasil Prediksi: No**")
                st.write(
                    "Responden diprediksi tidak cenderung mencari treatment kesehatan mental."
                )
        else:
            st.info("Lengkapi 8 pertanyaan di sebelah kiri, lalu klik **Lihat Hasil Analisis**.")
        st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# HALAMAN 2: PERFORMA MODEL
# =========================================================
elif menu == "📊 Performa Model":
    st.markdown("""
    <div class="hero-card">
        <h2 style="margin:0; color:white;">Evaluasi Skenario Model</h2>
        <p style="margin:6px 0 0 0; opacity:0.95;">
            Perbandingan hasil pengujian skenario pelatihan model pada data uji.
        </p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Akurasi Terbaik", "81,35%", "Skenario 2: Ensemble + SMOTE")
        st.markdown('</div>', unsafe_allow_html=True)
    with m2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("F1-Score", "81,85%", "Seimbang di kedua kelas")
        st.markdown('</div>', unsafe_allow_html=True)
    with m3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("ROC-AUC", "88,92%", "Sangat baik")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Tabel Perbandingan Skenario")

    if eval_df is not None and isinstance(eval_df, pd.DataFrame):
        st.dataframe(eval_df, width="stretch", hide_index=True)
    else:
        data_fallback = pd.DataFrame([
            {"Skenario": "Model Dasar (Logistic Regression)", "Accuracy": "80,16%", "Precision": "79,55%", "Recall": "82,03%", "F1-Score": "80,77%", "ROC-AUC": "88,84%"},
            {"Skenario": "Skenario 1: Ensemble Standar", "Accuracy": "80,95%", "Precision": "79,85%", "Recall": "83,59%", "F1-Score": "81,68%", "ROC-AUC": "89,04%"},
            {"Skenario": "Skenario 2: Ensemble + SMOTE", "Accuracy": "81,35%", "Precision": "80,92%", "Recall": "82,81%", "F1-Score": "81,85%", "ROC-AUC": "88,92%"},
            {"Skenario": "Skenario 3: Ensemble + Class Weight", "Accuracy": "80,95%", "Precision": "79,41%", "Recall": "84,38%", "F1-Score": "81,82%", "ROC-AUC": "89,00%"},
        ])
        st.dataframe(data_fallback, width="stretch", hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# HALAMAN 3: PANDUAN SINGKAT
# =========================================================
else:
    st.markdown("""
    <div class="hero-card">
        <h2 style="margin:0; color:white;">Panduan Singkat</h2>
        <p style="margin:6px 0 0 0; opacity:0.95;">
            Cara penggunaan form 8 pertanyaan dan pembacaan hasil prediksi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("""
    - **Form disederhanakan menjadi 8 pertanyaan** berbahasa Indonesia agar lebih cepat diisi dibanding 23 kolom mentah.
    - **Kolom pendukung lainnya** diisi nilai standar agar tetap cocok dengan pipeline model yang sudah dilatih.
    - **Threshold keputusan 0.50 (50%)**: probabilitas di bawah `50%` mengarah ke **No**, dan `50%` ke atas mengarah ke **Yes**.
    """)
    st.markdown('</div>', unsafe_allow_html=True)
