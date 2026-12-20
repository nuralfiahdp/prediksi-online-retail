
import os
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Harga Online Retail",
    page_icon="🛒",
    layout="centered"
)

# Lokasi file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_online_retail.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "metadata.json")

# Memuat model
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "File model_online_retail.pkl tidak ditemukan."
        )
    return joblib.load(MODEL_PATH)

# Memuat metadata
@st.cache_data
def load_metadata():
    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            "File metadata.json tidak ditemukan."
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

# Judul aplikasi
st.title("🛒 Prediksi Harga Produk Online Retail")
st.write(
    "Masukkan informasi transaksi untuk memperkirakan "
    "harga satuan produk."
)

# Memuat model dan metadata
try:
    model = load_model()
    metadata = load_metadata()

    years = metadata["years"]
    countries = metadata["countries"]

    if not years or not countries:
        raise ValueError("Data Year atau Country kosong.")

except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

except Exception as e:
    st.error(f"Gagal memuat model atau metadata: {e}")
    st.stop()

# Input pengguna
st.subheader("Input Data Transaksi")

quantity = st.number_input(
    "Quantity",
    min_value=1.0,
    value=1.0,
    step=1.0
)

year = st.selectbox(
    "Year",
    years
)

month = st.slider("Month", 1, 12, 6)
day = st.slider("Day", 1, 31, 15)
hour = st.slider("Hour", 0, 23, 12)

country = st.selectbox(
    "Country",
    countries
)

# Tombol prediksi
if st.button("Prediksi UnitPrice", type="primary"):

    try:
        data_input = pd.DataFrame([{
            "Quantity": quantity,
            "Year": int(year),
            "Month": month,
            "Day": day,
            "Hour": hour,
            "Country": country
        }])

        hasil = float(model.predict(data_input)[0])

        st.subheader("Hasil Prediksi")
        st.metric("Prediksi UnitPrice", f"{hasil:.4f}")

        st.success("Prediksi berhasil dilakukan!")

        # Visualisasi hasil
        fig, ax = plt.subplots()

        ax.bar(["Prediksi UnitPrice"], [hasil])
        ax.set_ylabel("Harga Satuan")
        ax.set_title("Hasil Prediksi Harga Produk")

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Hasil prediksi merupakan estimasi berdasarkan "
            "pola data transaksi yang digunakan."
        )

    except Exception as e:
        st.error(f"Prediksi gagal dilakukan: {e}")

# Informasi model
st.divider()
st.subheader("Informasi Model")

st.write("Algoritma: Multiple Linear Regression")
st.write("Dataset: Online Retail")
st.write("Target: UnitPrice")
st.write("Jumlah fitur: 6")
st.write("Evaluasi MAE: 1.7206")
st.write("Evaluasi RMSE: 2.2034")
st.write("Evaluasi R²: 0.1549")
