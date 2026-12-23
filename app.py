
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib
import html
import os

from io import BytesIO
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RADIAL | Chest X-Ray Retrieval",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. CONFIGURATION
# =========================================================

HF_REPO_ID = "dhifasalsa/chest-xray-retrieval-gallery"
HF_REPO_TYPE = "dataset"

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

GALLERY_INDEX_FILE = "deployment/gallery_index.csv"

EXPERIMENT_FILES = {
    "Semua Metrik": "deployment/results/hasil_retrieval_semua_metrik.csv",
    "Hasil Utama": "deployment/results/hasil_retrieval_utama.csv",
    "Top 10 Retrieval": "deployment/results/top10_retrieval_per_query.csv"
}

GALLERY_TOTAL = 5217
NORMAL_TOTAL = 1341
PNEUMONIA_TOTAL = 3876


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F8F6F5;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #EAE2E3;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}

.sidebar-logo {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #761F36;
}

.sidebar-subtitle {
    color: #95868A;
    font-size: 10px;
    letter-spacing: 1.5px;
    font-weight: 700;
    margin-top: -5px;
}

.sidebar-section {
    font-size: 10px;
    font-weight: 800;
    color: #A39498;
    letter-spacing: 1.5px;
    margin-top: 25px;
    margin-bottom: 8px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 9px;
    padding: 10px 12px;
    color: #62565A;
    font-size: 13px;
    font-weight: 600;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #F5E9ED;
    color: #761F36;
    border-left: 3px solid #761F36;
}

/* TITLES */

.section-title {
    color: #761F36;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 3px;
}

.section-description {
    color: #887C80;
    font-size: 13px;
    margin-bottom: 20px;
}

/* METRIC CARDS */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #EEE6E6;
    border-left: 4px solid #F2C94C;
    border-radius: 12px;
    padding: 17px 18px;
    min-height: 112px;
    height: 112px;
    box-sizing: border-box;
}

.metric-label {
    color: #8A7C80;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: .5px;
}

.metric-value {
    color: #761F36;
    font-size: 27px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #A69A9D;
    font-size: 10px;
    margin-top: 3px;
}

/* INFO CARDS */

.info-card {
    background: #FFFFFF;
    border: 1px solid #EEE6E6;
    border-radius: 12px;
    padding: 18px;
    height: 100%;
    box-sizing: border-box;
}

.info-card-title {
    color: #761F36;
    font-size: 14px;
    font-weight: 800;
    margin-bottom: 8px;
}

.info-card-text {
    color: #76696D;
    font-size: 12px;
    line-height: 1.7;
}

/* BUTTONS */

.stButton > button {
    background: #761F36 !important;
    color: #FFFFFF !important;
    border: 1px solid #761F36 !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    min-height: 43px;
}

.stButton > button p,
.stButton > button span,
.stButton > button div {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background: #5E162A !important;
    border-color: #5E162A !important;
}

.stDownloadButton > button {
    background: #F2C94C !important;
    color: #5E162A !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
}

.stSelectbox label,
.stSlider label,
.stFileUploader label {
    color: #51464A !important;
    font-weight: 700 !important;
    font-size: 12px !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #EAE2E3;
    border-radius: 12px;
}

/* RESULT LABELS */

.result-normal {
    background: #E7F3EA;
    color: #34764A;
    padding: 5px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 800;
    display: inline-block;
}

.result-pneumonia {
    background: #FFF0E4;
    color: #B66B31;
    padding: 5px 9px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 800;
    display: inline-block;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #A39498;
    font-size: 10px;
    padding: 20px 0 5px 0;
}

hr {
    border-color: #EAE2E3;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HERO
# =========================================================

def show_hero(title, subtitle, eyebrow="RADIAL PLATFORM"):

    hero_html = f"""
    <div style="
        background:linear-gradient(115deg,#5E162A 0%,#761F36 65%,#91364D 100%);
        padding:30px 34px;
        border-radius:16px;
        position:relative;
        overflow:hidden;
        min-height:165px;
        font-family:Arial,sans-serif;
    ">

        <div style="
            color:#F2C94C;
            font-size:10px;
            font-weight:800;
            letter-spacing:2px;
            margin-bottom:12px;
        ">
            {html.escape(eyebrow)}
        </div>

        <div style="
            color:white;
            font-size:30px;
            font-weight:800;
            margin-bottom:9px;
        ">
            {html.escape(title)}
        </div>

        <div style="
            color:#F1DDE2;
            font-size:13px;
            max-width:680px;
            line-height:1.7;
        ">
            {html.escape(subtitle)}
        </div>

        <div style="
            position:absolute;
            right:35px;
            top:15px;
            color:rgba(255,255,255,0.08);
            font-size:105px;
            font-weight:800;
        ">X</div>

        <div style="
            position:absolute;
            bottom:0;
            right:0;
            width:110px;
            height:5px;
            background:#F2C94C;
        "></div>

    </div>
    """

    components.html(hero_html, height=185)


# =========================================================
# 5. UI HELPERS
# =========================================================

def show_section_title(title, description=""):

    st.markdown(
        f"""
        <div class="section-title">{html.escape(title)}</div>
        <div class="section-description">
            {html.escape(description)}
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-note">{html.escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def info_card(title, description):

    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-card-title">{html.escape(title)}</div>
            <div class="info-card-text">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 6. MODEL AND DATA LOADING
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model(model_name):

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILES[model_name],
        repo_type=HF_REPO_TYPE
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


@st.cache_data(show_spinner=False)
def load_embeddings(model_name):

    embedding_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=EMBEDDING_FILES[model_name],
        repo_type=HF_REPO_TYPE
    )

    data = np.load(embedding_path)

    return np.asarray(
        data["gallery"],
        dtype=np.float32
    )


@st.cache_data(show_spinner=False)
def load_gallery_index():

    index_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=GALLERY_INDEX_FILE,
        repo_type=HF_REPO_TYPE
    )

    return pd.read_csv(index_path)


@st.cache_data(show_spinner=False)
def load_gallery_image(label, filename):

    image_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"gallery/{label}/{filename}",
        repo_type=HF_REPO_TYPE
    )

    return Image.open(image_path).convert("RGB")


@st.cache_data(show_spinner=False)
def load_experiment_csv(filename):

    file_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        repo_type=HF_REPO_TYPE
    )

    return pd.read_csv(file_path)


# =========================================================
# 7. IMAGE PROCESSING
# =========================================================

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


def extract_feature(image, model_name):

    model = load_model(model_name)

    processed_image = preprocess_image(
        image,
        model_name
    )

    feature = model.predict(
        processed_image,
        verbose=0
    )

    return feature.reshape(1, -1)


# =========================================================
# 8. RETRIEVAL
# =========================================================

def perform_retrieval(
    image,
    model_name,
    top_k,
    similarity_method
):

    gallery_embeddings = load_embeddings(model_name)
    gallery_index = load_gallery_index()

    if len(gallery_embeddings) != len(gallery_index):

        raise ValueError(
            "Jumlah embedding tidak sama dengan jumlah data gallery index."
        )

    query_feature = extract_feature(
        image,
        model_name
    )

    if gallery_embeddings.shape[1] != query_feature.shape[1]:

        raise ValueError(
            "Dimensi query feature tidak sesuai dengan gallery embedding."
        )

    if similarity_method == "Cosine Similarity":

        scores = cosine_similarity(
            query_feature,
            gallery_embeddings
        )[0]

        sorted_indices = np.argsort(scores)[::-1]
        score_name = "Similarity"

    else:

        scores = np.linalg.norm(
            gallery_embeddings - query_feature,
            axis=1
        )

        sorted_indices = np.argsort(scores)
        score_name = "Distance"

    results = []

    for rank, index in enumerate(
        sorted_indices[:top_k],
        start=1
    ):

        row = gallery_index.iloc[index]

        filename = os.path.basename(
            str(row["relative_path"])
        )

        label = str(
            row["label"]
        ).upper()

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": label,
            score_name: float(scores[index])
        })

    return results


# =========================================================
# 9. EXPERIMENT HELPERS
# =========================================================

def find_column(dataframe, keywords):

    for column in dataframe.columns:

        normalized = str(column).lower().replace("_", "").replace(" ", "")

        for keyword in keywords:

            key = keyword.lower().replace("_", "").replace(" ", "")

            if key in normalized:
                return column

    return None


def normalize_model_name(value):

    value = str(value).lower().replace(" ", "")

    if "mobilenet" in value:
        return "MobileNetV2"

    if "densenet" in value:
        return "DenseNet121"

    if "cnn" in value:
        return "CNN"

    return str(value)


def prepare_metric_data(dataframe):

    if dataframe is None or dataframe.empty:
        return None

    model_column = find_column(
        dataframe,
        ["model", "extractor", "feature_extractor", "metode"]
    )

    if model_column is None:
        return None

    result = dataframe.copy()

    result["Model_Normalized"] = result[
        model_column
    ].apply(normalize_model_name)

    result = result[
        result["Model_Normalized"].isin(
            ["CNN", "MobileNetV2", "DenseNet121"]
        )
    ]

    return result


def show_experiment_chart(
    dataframe,
    metric_keywords,
    chart_title,
    description
):

    if dataframe is None or dataframe.empty:

        st.info(
            f"Data {chart_title} belum tersedia."
        )

        return

    metric_column = find_column(
        dataframe,
        metric_keywords
    )

    if metric_column is None:

        st.info(
            f"Kolom {chart_title} tidak ditemukan pada file CSV."
        )

        return

    chart_data = dataframe[
        ["Model_Normalized", metric_column]
    ].copy()

    chart_data[metric_column] = pd.to_numeric(
        chart_data[metric_column],
        errors="coerce"
    )

    chart_data = chart_data.dropna()

    chart_data = chart_data.groupby(
        "Model_Normalized",
        as_index=False
    )[metric_column].mean()

    if chart_data.empty:

        st.info(
            f"Nilai {chart_title} belum tersedia."
        )

        return

    chart_data = chart_data.set_index(
        "Model_Normalized"
    )

    st.markdown(
        f"**{chart_title}**"
    )

    st.bar_chart(
        chart_data,
        y=metric_column,
        color="#761F36"
    )

    st.caption(description)


# =========================================================
# 10. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-logo">RADIAL</div>
        <div class="sidebar-subtitle">
            RADIOLOGY IMAGE ANALYSIS
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-section">MAIN MENU</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Beranda",
            "Image Retrieval",
            "Gallery Overview",
            "Experiment Results"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="sidebar-section">SYSTEM INFORMATION</div>
        <div style="
            color:#761F36;
            font-size:12px;
            font-weight:700;
        ">
            RADIAL v1.0
        </div>
        <div style="
            color:#9B8D91;
            font-size:10px;
            margin-top:5px;
            line-height:1.6;
        ">
            Platform pencarian gambar Chest X-Ray
            <br>
            CNN · MobileNetV2 · DenseNet121
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 11. BERANDA
# =========================================================

if page == "Beranda":

    show_hero(
        "Chest X-Ray Image Retrieval",
        "Platform pencarian gambar rontgen dada berdasarkan kemiripan fitur visual menggunakan model deep learning.",
        "WELCOME TO RADIAL"
    )

    st.write("")

    show_section_title(
        "System Overview",
        "Ringkasan dataset dan model yang tersedia pada sistem RADIAL."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "TOTAL GALLERY IMAGES",
            f"{GALLERY_TOTAL:,}",
            "Jumlah seluruh gambar"
        )

    with col2:
        metric_card(
            "NORMAL IMAGES",
            f"{NORMAL_TOTAL:,}",
            "Gambar dengan kelas NORMAL"
        )

    with col3:
        metric_card(
            "PNEUMONIA IMAGES",
            f"{PNEUMONIA_TOTAL:,}",
            "Gambar dengan kelas PNEUMONIA"
        )

    with col4:
        metric_card(
            "FEATURE EXTRACTORS",
            "3",
            "Model ekstraksi fitur"
        )

    st.write("")

    show_section_title(
        "About RADIAL",
        "Mengenal fungsi dan tujuan platform."
    )

    left, right = st.columns(2)

    with left:

        info_card(
            "What is RADIAL?",
            "RADIAL merupakan platform pencarian gambar rontgen dada yang menampilkan gambar-gambar dengan kemiripan visual tertinggi berdasarkan fitur yang diekstraksi dari gambar masukan."
        )

    with right:

        info_card(
            "System Purpose",
            "Sistem ini digunakan untuk mengeksplorasi kemiripan gambar dan membandingkan performa beberapa model ekstraksi fitur. Hasilnya bukan merupakan diagnosis medis."
        )

    st.write("")

    show_section_title(
        "How It Works",
        "Tahapan proses pencarian gambar pada sistem RADIAL."
    )

    # Empat kartu dibuat dalam satu komponen HTML agar ukuran,
    # tinggi, jarak, dan posisi teks benar-benar seragam.

    how_it_works_html = """
    <div style="
        display:grid;
        grid-template-columns:repeat(4, minmax(0, 1fr));
        gap:14px;
        font-family:Arial,sans-serif;
        width:100%;
        box-sizing:border-box;
    ">

        <div style="
            height:158px;
            box-sizing:border-box;
            background:#FFFFFF;
            border:1px solid #EEE6E6;
            border-radius:12px;
            padding:17px;
            display:flex;
            flex-direction:column;
        ">
            <div style="color:#F2C94C;font-size:25px;font-weight:800;">01</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">Upload Image</div>
            <div style="color:#76696D;font-size:11px;line-height:1.6;margin-top:7px;">
                Pengguna mengunggah gambar rontgen dada sebagai gambar masukan.
            </div>
        </div>

        <div style="
            height:158px;
            box-sizing:border-box;
            background:#FFFFFF;
            border:1px solid #EEE6E6;
            border-radius:12px;
            padding:17px;
            display:flex;
            flex-direction:column;
        ">
            <div style="color:#F2C94C;font-size:25px;font-weight:800;">02</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">Feature Extraction</div>
            <div style="color:#76696D;font-size:11px;line-height:1.6;margin-top:7px;">
                Model deep learning mengekstraksi fitur visual dari gambar.
            </div>
        </div>

        <div style="
            height:158px;
            box-sizing:border-box;
            background:#FFFFFF;
            border:1px solid #EEE6E6;
            border-radius:12px;
            padding:17px;
            display:flex;
            flex-direction:column;
        ">
            <div style="color:#F2C94C;font-size:25px;font-weight:800;">03</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">Similarity Comparison</div>
            <div style="color:#76696D;font-size:11px;line-height:1.6;margin-top:7px;">
                Fitur gambar dibandingkan dengan embedding pada galeri.
            </div>
        </div>

        <div style="
            height:158px;
            box-sizing:border-box;
            background:#FFFFFF;
            border:1px solid #EEE6E6;
            border-radius:12px;
            padding:17px;
            display:flex;
            flex-direction:column;
        ">
            <div style="color:#F2C94C;font-size:25px;font-weight:800;">04</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">View Results</div>
            <div style="color:#76696D;font-size:11px;line-height:1.6;margin-top:7px;">
                Sistem menampilkan gambar dengan kemiripan tertinggi.
            </div>
        </div>

    </div>
    """

    components.html(
        how_it_works_html,
        height=180,
        scrolling=False
    )

    st.write("")

    show_section_title(
        "Available Feature Extractors",
        "Model yang digunakan untuk menghasilkan representasi fitur gambar."
    )

    model_cols = st.columns(3)

    model_details = [
        ("CNN", "Convolutional Neural Network", "128 dimensi"),
        ("MobileNetV2", "Arsitektur convolutional yang ringan", "1280 dimensi"),
        ("DenseNet121", "Arsitektur dengan koneksi antarlapisan yang rapat", "1024 dimensi")
    ]

    for col, item in zip(model_cols, model_details):

        with col:

            info_card(
                item[0],
                f"{item[1]}. Ukuran embedding: {item[2]}."
            )


# =========================================================
# 12. IMAGE RETRIEVAL
# =========================================================

elif page == "Image Retrieval":

    show_hero(
        "Image Retrieval",
        "Unggah gambar rontgen dada untuk mencari gambar lain yang memiliki kemiripan visual dari galeri.",
        "IMAGE SEARCH"
    )

    st.write("")

    show_section_title(
        "Custom Image Retrieval",
        "Atur model, metode pengukuran, dan jumlah hasil pencarian."
    )

    with st.container(border=True):

        config1, config2, config3 = st.columns([1.2, 1, 1])

        with config1:

            selected_model = st.selectbox(
                "Feature Extractor",
                ["CNN", "MobileNetV2", "DenseNet121"]
            )

        with config2:

            top_k = st.selectbox(
                "Top-K Results",
                [5, 10],
                index=1
            )

        with config3:

            similarity_method = st.selectbox(
                "Similarity Method",
                ["Cosine Similarity", "Euclidean Distance"]
            )

        st.caption(
            "Cosine Similarity: nilai lebih tinggi menunjukkan kemiripan lebih besar. Euclidean Distance: nilai lebih rendah menunjukkan jarak lebih dekat."
        )

    st.write("")

    upload_col, preview_col = st.columns([1.05, 1])

    with upload_col:

        st.markdown("**Upload Query Image**")

        uploaded_file = st.file_uploader(
            "Pilih gambar Chest X-Ray",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded_file is None:

            st.markdown(
                """
                <div style="
                    border:1.5px dashed #D9C8CD;
                    border-radius:12px;
                    background:#FFFFFF;
                    padding:25px 15px;
                    text-align:center;
                    color:#95868A;
                ">
                    <div style="font-size:27px;color:#761F36;margin-bottom:8px;">＋</div>
                    <div style="font-size:13px;font-weight:700;color:#761F36;">
                        No image selected
                    </div>
                    <div style="font-size:11px;margin-top:5px;">
                        Unggah gambar JPG atau PNG untuk memulai.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    with preview_col:

        st.markdown("**Query Image Preview**")

        if uploaded_file is not None:

            query_image = Image.open(
                uploaded_file
            ).convert("RGB")

            preview_image = query_image.copy()
            preview_image.thumbnail((320, 320))

            st.image(
                preview_image,
                width=300
            )

        else:

            st.markdown(
                """
                <div style="
                    height:150px;
                    border:1px solid #EEE6E6;
                    border-radius:12px;
                    background:#FFFFFF;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    color:#A39498;
                    font-size:12px;
                ">
                    Pratinjau gambar akan muncul di sini.
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    find_col, empty_col = st.columns([1, 5])

    with find_col:

        find_clicked = st.button(
            "Find Similar Images",
            use_container_width=True
        )

    if "retrieval_results" not in st.session_state:
        st.session_state.retrieval_results = None

    if "retrieval_signature" not in st.session_state:
        st.session_state.retrieval_signature = None

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.md5(
            image_bytes
        ).hexdigest()

        current_signature = (
            image_hash,
            selected_model,
            top_k,
            similarity_method
        )

        if st.session_state.retrieval_signature != current_signature:
            st.session_state.retrieval_results = None

        if find_clicked:

            try:

                with st.spinner(
                    "Memproses gambar dan mencari hasil yang mirip..."
                ):

                    query_image = Image.open(
                        BytesIO(image_bytes)
                    ).convert("RGB")

                    results = perform_retrieval(
                        query_image,
                        selected_model,
                        top_k,
                        similarity_method
                    )

                    st.session_state.retrieval_results = results
                    st.session_state.retrieval_signature = current_signature

            except Exception as error:

                st.error(
                    f"Retrieval gagal: {error}"
                )

        results = st.session_state.retrieval_results

        if results is not None:

            st.write("")

            show_section_title(
                "Retrieval Results",
                f"Menampilkan {len(results)} gambar dengan kemiripan visual tertinggi."
            )

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:

                metric_card(
                    "FEATURE EXTRACTOR",
                    selected_model,
                    "Model yang digunakan"
                )

            with result_col2:

                metric_card(
                    "SIMILARITY METHOD",
                    "Cosine" if similarity_method == "Cosine Similarity" else "Euclidean",
                    similarity_method
                )

            with result_col3:

                metric_card(
                    "RETRIEVED IMAGES",
                    len(results),
                    "Jumlah gambar ditemukan"
                )

            st.write("")

            for start in range(0, len(results), 5):

                row_results = results[start:start + 5]
                result_columns = st.columns(5)

                for col, result in zip(result_columns, row_results):

                    with col:

                        with st.container(border=True):

                            try:

                                gallery_image = load_gallery_image(
                                    result["Label"],
                                    result["Filename"]
                                )

                                contained = ImageOps.contain(
                                    gallery_image,
                                    (200, 200)
                                )

                                canvas = Image.new(
                                    "RGB",
                                    (200, 200),
                                    (245, 242, 241)
                                )

                                x = (200 - contained.width) // 2
                                y = (200 - contained.height) // 2

                                canvas.paste(
                                    contained,
                                    (x, y)
                                )

                                st.image(
                                    canvas,
                                    width=200
                                )

                            except Exception:

                                st.warning("Gambar tidak tersedia.")

                            if result["Label"] == "NORMAL":

                                st.markdown(
                                    '<div class="result-normal">NORMAL</div>',
                                    unsafe_allow_html=True
                                )

                            else:

                                st.markdown(
                                    '<div class="result-pneumonia">PNEUMONIA</div>',
                                    unsafe_allow_html=True
                                )

                            st.markdown(
                                f"""
                                <div style="
                                    color:#761F36;
                                    font-size:12px;
                                    font-weight:800;
                                    margin-top:9px;
                                ">
                                    Rank #{result["Rank"]}
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            if similarity_method == "Cosine Similarity":

                                score_text = f'{result["Similarity"] * 100:.2f}%'
                                score_label = "Similarity"

                            else:

                                score_text = f'{result["Distance"]:.4f}'
                                score_label = "Distance"

                            st.markdown(
                                f"""
                                <div style="
                                    font-size:12px;
                                    font-weight:700;
                                    color:#51464A;
                                    margin-top:5px;
                                ">
                                    {score_label}: {score_text}
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            st.markdown(
                                f"""
                                <div style="
                                    font-size:10px;
                                    color:#96898D;
                                    margin-top:7px;
                                    overflow-wrap:anywhere;
                                    min-height:32px;
                                ">
                                    {html.escape(result["Filename"])}
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

            st.write("")

            show_section_title(
                "Retrieval Summary",
                "Informasi lengkap gambar yang berhasil ditemukan."
            )

            results_df = pd.DataFrame(results)

            if similarity_method == "Cosine Similarity":

                results_df["Similarity (%)"] = (
                    results_df["Similarity"] * 100
                ).round(2)

                results_df = results_df.drop(
                    columns=["Similarity"]
                )

            else:

                results_df["Distance"] = results_df[
                    "Distance"
                ].round(4)

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = results_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Retrieval Results",
                data=csv_data,
                file_name="radial_retrieval_results.csv",
                mime="text/csv"
            )

    else:

        st.info(
            "Unggah gambar terlebih dahulu untuk memulai pencarian."
        )

    st.write("")

    st.markdown(
        """
        <div style="
            background:#FFF7DE;
            border-left:4px solid #F2C94C;
            padding:13px 16px;
            border-radius:8px;
            color:#78632B;
            font-size:11px;
            line-height:1.7;
        ">
            <b>Important Notice</b><br>
            Hasil pencarian didasarkan pada kemiripan fitur visual gambar.
            Nilai similarity bukan tingkat keyakinan diagnosis dan tidak
            dapat digunakan sebagai pengganti pemeriksaan medis.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 13. GALLERY OVERVIEW
# =========================================================

elif page == "Gallery Overview":

    show_hero(
        "Gallery Overview",
        "Lihat informasi dan distribusi kumpulan gambar rontgen dada yang digunakan sebagai galeri referensi sistem.",
        "DATASET INFORMATION"
    )

    st.write("")

    show_section_title(
        "Gallery Statistics",
        "Ringkasan jumlah gambar pada galeri referensi."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        metric_card(
            "TOTAL IMAGES",
            f"{GALLERY_TOTAL:,}",
            "Jumlah seluruh gambar"
        )

    with col2:

        metric_card(
            "NORMAL",
            f"{NORMAL_TOTAL:,}",
            "Gambar kelas NORMAL"
        )

    with col3:

        metric_card(
            "PNEUMONIA",
            f"{PNEUMONIA_TOTAL:,}",
            "Gambar kelas PNEUMONIA"
        )

    st.write("")

    show_section_title(
        "Class Distribution",
        "Perbandingan jumlah gambar pada setiap kelas."
    )

    distribution_df = pd.DataFrame({
        "Class": ["NORMAL", "PNEUMONIA"],
        "Images": [NORMAL_TOTAL, PNEUMONIA_TOTAL]
    })

    chart_col, detail_col = st.columns([1.3, 1])

    with chart_col:

        st.bar_chart(
            distribution_df.set_index("Class"),
            color="#761F36"
        )

    with detail_col:

        normal_percentage = NORMAL_TOTAL / GALLERY_TOTAL * 100
        pneumonia_percentage = PNEUMONIA_TOTAL / GALLERY_TOTAL * 100

        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-card-title">NORMAL</div>
                <div style="
                    color:#34764A;
                    font-size:25px;
                    font-weight:800;
                ">{normal_percentage:.2f}%</div>
                <div class="info-card-text">
                    {NORMAL_TOTAL:,} gambar
                </div>
                <hr>
                <div class="info-card-title">PNEUMONIA</div>
                <div style="
                    color:#B66B31;
                    font-size:25px;
                    font-weight:800;
                ">{pneumonia_percentage:.2f}%</div>
                <div class="info-card-text">
                    {PNEUMONIA_TOTAL:,} gambar
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    show_section_title(
        "Gallery Image Samples",
        "Contoh gambar dari masing-masing kelas pada galeri."
    )

    # Ambil data index satu kali untuk kedua contoh gambar.

    try:

        index_df = load_gallery_index()

        sample_cols = st.columns(2)

        sample_classes = [
            ("NORMAL", NORMAL_TOTAL),
            ("PNEUMONIA", PNEUMONIA_TOTAL)
        ]

        for col, (label, count) in zip(sample_cols, sample_classes):

            with col:

                # Kedua kartu memiliki struktur dan ruang yang sama.

                with st.container(border=True):

                    st.markdown(
                        f"""
                        <div style="
                            color:#761F36;
                            font-size:14px;
                            font-weight:800;
                            margin-bottom:3px;
                        ">
                            {label}
                        </div>
                        <div style="
                            color:#95868A;
                            font-size:11px;
                            margin-bottom:12px;
                        ">
                            {count:,} gambar tersedia
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    class_rows = index_df[
                        index_df["label"].astype(str).str.upper() == label
                    ]

                    if not class_rows.empty:

                        sample_row = class_rows.iloc[0]

                        sample_filename = os.path.basename(
                            str(sample_row["relative_path"])
                        )

                        sample_image = load_gallery_image(
                            label,
                            sample_filename
                        )

                        # Gambar diperkecil dan diberi kanvas seragam.

                        contained = ImageOps.contain(
                            sample_image,
                            (180, 180)
                        )

                        sample_canvas = Image.new(
                            "RGB",
                            (180, 180),
                            (245, 242, 241)
                        )

                        x = (180 - contained.width) // 2
                        y = (180 - contained.height) // 2

                        sample_canvas.paste(
                            contained,
                            (x, y)
                        )

                        st.image(
                            sample_canvas,
                            width=180
                        )

                        st.markdown(
                            f"""
                            <div style="
                                color:#96898D;
                                font-size:10px;
                                margin-top:8px;
                                overflow-wrap:anywhere;
                                min-height:30px;
                            ">
                                {html.escape(sample_filename)}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    else:

                        st.info(
                            "Contoh gambar belum tersedia."
                        )

    except Exception as error:

        st.warning(
            f"Data galeri belum dapat dimuat: {error}"
        )

    st.write("")

    show_section_title(
        "Dataset Information",
        "Informasi mengenai struktur data galeri."
    )

    info_card(
        "Gallery Structure",
        "Galeri terdiri dari gambar kelas NORMAL dan PNEUMONIA. Setiap gambar memiliki informasi indeks pada gallery_index.csv dan embedding fitur yang digunakan dalam proses pencarian gambar."
    )


# =========================================================
# 14. EXPERIMENT RESULTS
# =========================================================

elif page == "Experiment Results":

    show_hero(
        "Experiment Results",
        "Lihat hasil evaluasi dan perbandingan performa model CNN, MobileNetV2, dan DenseNet121.",
        "MODEL EVALUATION"
    )

    st.write("")

    show_section_title(
        "Experimental Overview",
        "Visualisasi hasil eksperimen berdasarkan file evaluasi."
    )

    st.info(
        "Grafik menggunakan data CSV hasil eksperimen yang tersimpan di repositori Hugging Face."
    )

    experiment_data = {}

    with st.spinner("Memuat data hasil eksperimen..."):

        for title, filename in EXPERIMENT_FILES.items():

            try:

                experiment_data[title] = load_experiment_csv(
                    filename
                )

            except Exception:

                experiment_data[title] = None

    with st.expander(
        "Experiment File Status",
        expanded=False
    ):

        for title, filename in EXPERIMENT_FILES.items():

            if experiment_data[title] is not None:

                st.success(
                    f"{title}: berhasil dimuat"
                )

            else:

                st.warning(
                    f"{title}: file belum ditemukan atau gagal dimuat"
                )

                st.caption(filename)

    main_data = experiment_data["Hasil Utama"]

    if main_data is None:
        main_data = experiment_data["Semua Metrik"]

    prepared_data = prepare_metric_data(
        main_data
    )

    st.write("")

    show_section_title(
        "Model Performance Comparison",
        "Perbandingan hasil evaluasi dari setiap model."
    )

    if prepared_data is not None:

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            show_experiment_chart(
                prepared_data,
                ["precision@10", "precision_at_10", "p@10"],
                "Precision@10",
                "Nilai lebih tinggi menunjukkan ketepatan hasil pencarian yang lebih baik."
            )

        with metric_col2:

            show_experiment_chart(
                prepared_data,
                ["map@10", "map_at_10", "mean_average_precision"],
                "mAP@10",
                "Nilai lebih tinggi menunjukkan kualitas peringkat hasil pencarian yang lebih baik."
            )

        st.write("")

        metric_col3, metric_col4 = st.columns(2)

        with metric_col3:

            show_experiment_chart(
                prepared_data,
                ["recall@10", "recall_at_10", "r@10"],
                "Recall@10",
                "Nilai lebih tinggi menunjukkan cakupan hasil pencarian yang lebih baik."
            )

        with metric_col4:

            show_experiment_chart(
                prepared_data,
                ["ndcg@10", "ndcg_at_10"],
                "NDCG@10",
                "Nilai lebih tinggi menunjukkan urutan hasil pencarian yang lebih baik."
            )

        st.write("")

        show_section_title(
            "Experiment Data Table",
            "Tabel data hasil eksperimen yang digunakan dalam visualisasi."
        )

        st.dataframe(
            main_data,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "File hasil eksperimen belum dapat dibaca atau kolom model belum dikenali. Periksa lokasi file dan nama kolom CSV."
        )

    all_metrics_data = experiment_data["Semua Metrik"]

    if all_metrics_data is not None:

        st.write("")

        with st.expander(
            "View All Experiment Metrics",
            expanded=False
        ):

            st.dataframe(
                all_metrics_data,
                use_container_width=True,
                hide_index=True
            )

            csv_data = all_metrics_data.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download All Metrics",
                data=csv_data,
                file_name="radial_all_experiment_metrics.csv",
                mime="text/csv"
            )

    top10_data = experiment_data["Top 10 Retrieval"]

    if top10_data is not None:

        st.write("")

        show_section_title(
            "Top 10 Retrieval Examples",
            "Contoh catatan hasil pencarian dari eksperimen."
        )

        st.dataframe(
            top10_data.head(100),
            use_container_width=True,
            hide_index=True
        )

        csv_data = top10_data.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Top 10 Retrieval Data",
            data=csv_data,
            file_name="radial_top10_retrieval.csv",
            mime="text/csv"
        )

    st.write("")

    show_section_title(
        "Evaluated Feature Extractors",
        "Model yang digunakan dalam eksperimen."
    )

    model_cols = st.columns(3)

    model_details = [
        ("CNN", "Embedding berdimensi 128"),
        ("MobileNetV2", "Embedding berdimensi 1280"),
        ("DenseNet121", "Embedding berdimensi 1024")
    ]

    for col, item in zip(model_cols, model_details):

        with col:

            info_card(
                item[0],
                item[1]
            )

    st.markdown(
        """
        <div style="
            background:#FFF7DE;
            border-left:4px solid #F2C94C;
            padding:13px 16px;
            border-radius:8px;
            color:#78632B;
            font-size:11px;
            line-height:1.7;
            margin-top:20px;
        ">
            <b>Evaluation Note</b><br>
            Metrik eksperimen digunakan untuk mengevaluasi performa
            pencarian gambar berdasarkan protokol penelitian.
            Hasil evaluasi tidak menunjukkan kemampuan diagnosis medis.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        RADIAL · Chest X-Ray Image Retrieval Platform
        <br>
        CNN · MobileNetV2 · DenseNet121
    </div>
    """,
    unsafe_allow_html=True
)
