import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="COVID-19 Smart Detection",
    page_icon="🧬",
    layout="wide"
)

# =====================================================
# STYLE (PUTIH & BIRU + HILANGKAN HEADER STREAMLIT)
# =====================================================
st.markdown("""
<style>

/* === SEMBUNYIKAN HEADER & TOOLBAR STREAMLIT === */
header {visibility: hidden;}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display:none;}

/* === BACKGROUND === */
.main {
    background-color: #ffffff;
}

/* === TITLE === */
.title {
    font-size: 42px;
    font-weight: 700;
    color: #0d6efd;
}

/* === SUBTITLE === */
.subtitle {
    font-size: 18px;
    color: #5c6c7c;
    margin-bottom: 25px;
}

/* === CARD === */
.card {
    background-color: #ffffff;
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #e3f2fd;
    box-shadow: 0px 8px 28px rgba(13,110,253,0.08);
    margin-bottom: 20px;
}

/* === BUTTON === */
.stButton>button {
    background: linear-gradient(135deg, #0d6efd, #3b82f6);
    color: white;
    border: none;
    padding: 14px;
    border-radius: 14px;
    font-size: 16px;
    font-weight: 600;
    width: 100%;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #0b5ed7, #2563eb);
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER APLIKASI
# =====================================================
st.markdown('<div class="title">🧬 COVID-19 Smart Detection System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Sistem Deteksi Gejala COVID-19 Berbasis Decision Tree</div>',
    unsafe_allow_html=True
)

# =====================================================
# LOAD DATA CSV
# =====================================================
@st.cache_data
def load_data():
    return pd.read_csv("Dataset_Gejala_COVID19.csv")

df = load_data()

# =====================================================
# PREPROCESSING
# =====================================================
df = df.drop(columns=["No"])  # buang kolom ID

encoder = LabelEncoder()
for col in df.columns:
    df[col] = encoder.fit_transform(df[col])

X = df.drop("Hasil Diagnosa", axis=1)
y = df["Hasil Diagnosa"]

# =====================================================
# MODEL DECISION TREE
# =====================================================
model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=4,
    random_state=42
)
model.fit(X, y)

# =====================================================
# LAYOUT 2 KOLOM
# =====================================================
col_input, col_output = st.columns([1.2, 1])

# =====================================================
# KOLOM INPUT
# =====================================================
with col_input:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🩺 Input Gejala Pasien")

    def opsi(label):
        return st.selectbox(label, ["Tidak", "Ya"])

    input_user = {
        "Demam": opsi("Demam"),
        "Batuk": opsi("Batuk"),
        "Sesak Napas": opsi("Sesak Napas"),
        "Kehilangan Penciuman": opsi("Kehilangan Penciuman"),
        "Sakit Tenggorokan": opsi("Sakit Tenggorokan"),
        "Nyeri Otot": opsi("Nyeri Otot"),
        "Kelelahan": opsi("Kelelahan"),
        "Kontak Erat": opsi("Kontak Erat")
    }

    tombol = st.button("🔍 Analisis & Prediksi")
    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# KOLOM OUTPUT
# =====================================================
with col_output:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📊 Hasil Diagnosa")

    if tombol:
        data_pasien = pd.DataFrame([{
            k: 1 if v == "Ya" else 0
            for k, v in input_user.items()
        }], columns=X.columns)

        hasil = model.predict(data_pasien)[0]
        probabilitas = model.predict_proba(data_pasien)[0]

        if hasil == 1:
            st.error("⚠️ **POSITIF COVID-19**")
            st.write(f"**Tingkat keyakinan model:** {probabilitas[1]*100:.2f}%")
        else:
            st.success("✅ **NEGATIF COVID-19**")
            st.write(f"**Tingkat keyakinan model:** {probabilitas[0]*100:.2f}%")
    else:
        st.info("Silakan input gejala di sebelah kiri lalu klik **Analisis & Prediksi**.")

    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# DISCLAIMER
# =====================================================
st.info(
    "⚠️ Aplikasi ini merupakan sistem pendukung keputusan berbasis data "
    "dan tidak menggantikan diagnosis resmi tenaga medis."
)
