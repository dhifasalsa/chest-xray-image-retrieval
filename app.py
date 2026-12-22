
import streamlit as st
from PIL import Image

# Konfigurasi halaman
st.set_page_config(
    page_title="Chest X-Ray Image Retrieval",
    page_icon="🩻",
    layout="wide"
)

# Judul aplikasi
st.title("🩻 Chest X-Ray Image Retrieval")
st.write(
    "Sistem temu kembali citra Chest X-Ray "
    "menggunakan CNN, MobileNetV2, dan DenseNet121."
)

st.info(
    "Aplikasi ini merupakan proyek eksperimen akademik, "
    "bukan alat diagnosis medis."
)

# Sidebar
st.sidebar.header("Pengaturan Retrieval")

model_name = st.sidebar.selectbox(
    "Pilih Model",
    ["CNN", "MobileNetV2", "DenseNet121"]
)

metric = st.sidebar.selectbox(
    "Metode Similarity",
    ["Cosine Similarity", "Euclidean Distance"]
)

top_k = st.sidebar.selectbox(
    "Jumlah Hasil Retrieval",
    [5, 10]
)

# Upload gambar
st.subheader("Upload Gambar Chest X-Ray")

uploaded_file = st.file_uploader(
    "Pilih gambar X-Ray",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Gambar Query",
        width=350
    )

    st.write("Model:", model_name)
    st.write("Metode:", metric)
    st.write("Jumlah hasil:", top_k)
