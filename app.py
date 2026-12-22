
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import os

from PIL import Image
from pathlib import PurePosixPath
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity


# ==============================
# KONFIGURASI
# ==============================

st.set_page_config(
    page_title="Chest X-Ray Image Retrieval",
    page_icon="🩻",
    layout="wide"
)

HF_REPO = "dhifasalsa/chest-xray-retrieval-gallery"

MODEL_FILES = {
    "CNN": "deployment/models/CNN_extractor.keras",
    "MobileNetV2": "deployment/models/MobileNetV2_extractor.keras",
    "DenseNet121": "deployment/models/DenseNet121_extractor.keras"
}

EMBEDDING_FILES = {
    "CNN": "deployment/embeddings/CNN_embeddings.npz",
    "MobileNetV2": "deployment/embeddings/MobileNetV2_embeddings.npz",
    "DenseNet121": "deployment/embeddings/DenseNet121_embeddings.npz"
}


# ==============================
# LOAD MODEL
# ==============================

@st.cache_resource
def load_model(model_name):
    model_path = hf_hub_download(
        repo_id=HF_REPO,
        filename=MODEL_FILES[model_name],
        repo_type="dataset"
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


# ==============================
# LOAD EMBEDDING
# ==============================

@st.cache_resource
def load_embeddings(model_name):
    embedding_path = hf_hub_download(
        repo_id=HF_REPO,
        filename=EMBEDDING_FILES[model_name],
        repo_type="dataset"
    )

    data = np.load(embedding_path)

    return data["gallery"].astype("float32")


# ==============================
# LOAD GALLERY INDEX
# ==============================

@st.cache_data
def load_gallery_index():
    index_path = hf_hub_download(
        repo_id=HF_REPO,
        filename="deployment/gallery_index.csv",
        repo_type="dataset"
    )

    return pd.read_csv(index_path)


# ==============================
# PREPROCESSING QUERY
# ==============================

def preprocess_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    if model_name == "MobileNetV2":
        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

    elif model_name == "DenseNet121":
        image_array = tf.keras.applications.densenet.preprocess_input(
            image_array
        )

    return image_array


# ==============================
# FEATURE EXTRACTION
# ==============================

def extract_feature(image, model_name):

    model = load_model(model_name)

    image_array = preprocess_image(
        image,
        model_name
    )

    feature = model.predict(
        image_array,
        verbose=0
    )

    return feature.astype("float32")


# ==============================
# LOAD GALLERY IMAGE
# ==============================

@st.cache_data
def load_gallery_image(label, filename):

    image_path = f"gallery/{label}/{filename}"

    path = hf_hub_download(
        repo_id=HF_REPO,
        filename=image_path,
        repo_type="dataset"
    )

    return Image.open(path).convert("RGB")


# ==============================
# USER INTERFACE
# ==============================

st.title("🩻 Chest X-Ray Image Retrieval")

st.write(
    "Sistem temu kembali citra Chest X-Ray "
    "menggunakan CNN, MobileNetV2, dan DenseNet121."
)

st.info(
    "Aplikasi ini merupakan proyek eksperimen akademik, "
    "bukan alat diagnosis medis."
)

st.sidebar.header("Pengaturan Retrieval")

model_name = st.sidebar.selectbox(
    "Pilih Model",
    ["CNN", "MobileNetV2", "DenseNet121"]
)

top_k = st.sidebar.selectbox(
    "Jumlah Hasil Retrieval",
    [5, 10]
)

st.subheader("Upload Gambar Chest X-Ray")

uploaded_file = st.file_uploader(
    "Pilih gambar X-Ray",
    type=["jpg", "jpeg", "png"]
)


# ==============================
# RETRIEVAL PROCESS
# ==============================

if uploaded_file is not None:

    query_image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.image(
            query_image,
            caption="Gambar Query",
            use_container_width=True
        )

    with col2:
        st.write("**Model:**", model_name)
        st.write("**Jumlah hasil:**", top_k)

    if st.button("Mulai Retrieval", type="primary"):

        with st.spinner("Sedang mencari gambar yang mirip..."):

            # Ekstraksi fitur query
            query_embedding = extract_feature(
                query_image,
                model_name
            )

            # Memuat embedding gallery
            gallery_embeddings = load_embeddings(
                model_name
            )

            # Menghitung cosine similarity
            similarities = cosine_similarity(
                query_embedding,
                gallery_embeddings
            )[0]

            # Mengurutkan hasil dari similarity tertinggi
            top_indices = np.argsort(
                similarities
            )[::-1][:top_k]

            # Memuat indeks gallery
            gallery_index = load_gallery_index()

            st.success("Retrieval berhasil!")

            st.subheader(
                f"Top-{top_k} Hasil Retrieval"
            )

            cols = st.columns(5)

            for rank, idx in enumerate(top_indices):

                row = gallery_index.iloc[int(idx)]

                filename = PurePosixPath(
                    row["relative_path"]
                ).name

                label = row["label"]

                result_image = load_gallery_image(
                    label,
                    filename
                )

                with cols[rank % 5]:

                    st.image(
                        result_image,
                        use_container_width=True
                    )

                    st.caption(
                        f"Rank {rank + 1}"
                    )

                    st.write(
                        f"**{label}**"
                    )

                    st.write(
                        f"Similarity: {similarities[idx] * 100:.2f}%"
                    )
