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

GALLERY_TOTAL = 5217
NORMAL_TOTAL = 1341
PNEUMONIA_TOTAL = 3876


# =========================================================
# 3. EXPERIMENT RESULTS DATA
# =========================================================

experiment_results = pd.DataFrame([
    ["CNN", "Cosine", 0.7456, 0.7466, 0.7403, 0.7393, 0.7065, 0.7478, 0.6672],
    ["CNN", "Euclidean", 0.7440, 0.7408, 0.7424, None, 0.6997, 0.7227, 0.6713],
    ["MobileNetV2", "Cosine", 0.8400, 0.8246, 0.8222, 0.8198, 0.7780, 0.6895, 0.7708],
    ["MobileNetV2", "Euclidean", 0.8496, 0.8403, 0.8386, None, 0.7900, 0.6871, 0.7984],
    ["DenseNet121", "Cosine", 0.8464, 0.8400, 0.8310, 0.8225, 0.7843, 0.7046, 0.7884],
    ["DenseNet121", "Euclidean", 0.8496, 0.8278, 0.8206, None, 0.7722, 0.6985, 0.7734],
    ["Random Baseline", "Cosine", 0.5760, 0.5677, 0.5638, 0.5633, 0.4339, 0.5619, 0.5015],
], columns=[
    "Model", "Similarity Method", "P@1", "P@5",
    "P@10", "P@20", "mAP@10", "mAP", "Macro P@10"
])

class_results = pd.DataFrame([
    ["CNN", 0.3761, 0.9583, 0.6672],
    ["MobileNetV2", 0.5662, 0.9754, 0.7708],
    ["DenseNet121", 0.6188, 0.9581, 0.7884],
    ["Random Baseline", 0.2534, 0.7496, 0.5015]
], columns=["Model", "NORMAL", "PNEUMONIA", "Macro P@10"])

extraction_time = pd.DataFrame([
    ["CNN", 46.1],
    ["MobileNetV2", 47.4],
    ["DenseNet121", 96.5]
], columns=["Model", "Time"])

search_time = pd.DataFrame([
    ["CNN", 0.5094],
    ["DenseNet121", 0.5653],
    ["MobileNetV2", 0.6426]
], columns=["Model", "Time"])


# =========================================================
# 4. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --maroon: #761F36;
    --dark-maroon: #5E162A;
    --soft-maroon: #F3E9EC;
    --yellow: #E8C66A;
    --page-bg: #F8F6F5;
    --card-bg: #FFFFFF;
    --text-main: #40373A;
    --text-muted: #827579;
    --border: #EAE3E3;
}

html, body, [class*="css"], [data-testid="stMarkdownContainer"] {
    font-family: 'Manrope', sans-serif !important;
    font-weight: 600 !important;
}

.stApp {
    background: var(--page-bg);
}

.block-container {
    padding-top: 1.7rem;
    padding-bottom: 2.5rem;
    max-width: 1500px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #5E162A 0%, #761F36 72%, #873149 100%);
    border-right: 1px solid #4E1223;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.8rem;
}

.sidebar-logo {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: 2px;
    color: #FFFFFF;
}

.sidebar-subtitle {
    color: #F1DDE2;
    font-size: 10px;
    letter-spacing: 1.4px;
    font-weight: 700;
    margin-top: -3px;
}

.sidebar-section {
    font-size: 10px;
    font-weight: 800;
    color: #E8C66A;
    letter-spacing: 1.4px;
    margin-top: 27px;
    margin-bottom: 10px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 7px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border-radius: 12px;
    padding: 10px 13px;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 750;
    transition: background 0.2s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.14);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #E8C66A;
    color: #5E162A;
    border: 1px solid #F0D98E;
}

/* HERO */

.hero-container {
    background: linear-gradient(115deg, #5E162A 0%, #761F36 65%, #8A344B 100%);
    padding: 32px 36px;
    border-radius: 19px;
    position: relative;
    overflow: hidden;
    min-height: 165px;
    box-sizing: border-box;
}

.hero-eyebrow {
    color: #E8C66A;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 30px;
    font-weight: 800;
    margin-bottom: 9px;
    letter-spacing: -0.7px;
}

.hero-subtitle {
    color: #F1DDE2;
    font-size: 13px;
    max-width: 680px;
    line-height: 1.8;
}

/* SECTION */

.section-title {
    color: #761F36;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -0.4px;
    margin-bottom: 5px;
}

.section-description {
    color: #827579;
    font-size: 12px;
    font-weight: 600;
    line-height: 1.7;
    margin-bottom: 19px;
}

/* METRIC CARD */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #EAE3E3;
    border-radius: 16px;
    padding: 19px 20px;
    min-height: 116px;
    box-sizing: border-box;
}

.metric-label {
    color: #827579;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.7px;
}

.metric-value {
    color: #761F36;
    font-size: 27px;
    font-weight: 800;
    margin-top: 9px;
    letter-spacing: -0.7px;
}

.metric-note {
    color: #A09397;
    font-size: 10px;
    font-weight: 600;
    margin-top: 4px;
}

/* INFO CARD */

.info-card {
    background: #FFFFFF;
    border: 1px solid #EAE3E3;
    border-radius: 16px;
    padding: 20px;
    min-height: 115px;
    box-sizing: border-box;
}

.info-card-title {
    color: #761F36;
    font-size: 14px;
    font-weight: 800;
    margin-bottom: 9px;
}

.info-card-text {
    color: #76696D;
    font-size: 12px;
    font-weight: 600;
    line-height: 1.8;
}

/* STREAMLIT CONTAINERS */

div[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #EAE3E3 !important;
    border-radius: 16px !important;
    background: #FFFFFF;
}

/* BUTTON */

.stButton > button {
    background: #761F36 !important;
    color: #FFFFFF !important;
    border: 1px solid #761F36 !important;
    border-radius: 11px !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
    min-height: 43px;
    transition: all 0.2s ease;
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
    background: #F0E2B8 !important;
    color: #5E162A !important;
    border: 1px solid #E6D5A4 !important;
    border-radius: 11px !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 800 !important;
}

.stDownloadButton > button p,
.stDownloadButton > button span {
    color: #5E162A !important;
}

/* INPUTS */

.stSelectbox label,
.stSlider label,
.stFileUploader label {
    color: #51464A !important;
    font-weight: 750 !important;
    font-size: 12px !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    border-radius: 10px;
    border-color: #E5DCDD;
}

.stTextInput input {
    border-radius: 10px;
}

/* RESULT LABELS */

.result-normal {
    background: #E8F1E9;
    color: #34764A;
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 10px;
    font-weight: 800;
    display: inline-block;
}

.result-pneumonia {
    background: #F9EDE3;
    color: #A96432;
    padding: 5px 10px;
    border-radius: 8px;
    font-size: 10px;
    font-weight: 800;
    display: inline-block;
}

/* TABLE */

[data-testid="stDataFrame"] {
    border: 1px solid #EAE3E3;
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"] {
    font-weight: 600 !important;
}

[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {
    font-weight: 600;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #A39498;
    font-size: 10px;
    font-weight: 600;
    padding: 25px 0 5px 0;
}

hr {
    border-color: #EAE3E3;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. UI HELPERS
# =========================================================

def show_hero(title, subtitle, eyebrow="RADIAL PLATFORM"):

    hero_html = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
    </style>

    <div style="
        background:linear-gradient(115deg,#5E162A 0%,#761F36 65%,#91364D 100%);
        padding:30px 34px;
        border-radius:19px;
        position:relative;
        overflow:hidden;
        min-height:165px;
        box-sizing:border-box;
        font-family:'Manrope',sans-serif;
    ">

        <div style="
            color:#E8C66A;
            font-size:10px;
            font-weight:800;
            letter-spacing:2px;
            margin-bottom:12px;
        ">
            {html.escape(eyebrow)}
        </div>

        <div style="
            color:#FFFFFF;
            font-size:30px;
            font-weight:800;
            margin-bottom:9px;
            letter-spacing:-0.7px;
        ">
            {html.escape(title)}
        </div>

        <div style="
            color:#F1DDE2;
            font-size:13px;
            font-weight:600;
            max-width:680px;
            line-height:1.8;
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
        ">
            X
        </div>

        <div style="
            position:absolute;
            bottom:0;
            right:0;
            width:110px;
            height:5px;
            background:#E8C66A;
        "></div>

    </div>
    """

    components.html(
        hero_html,
        height=185,
        scrolling=False
    )


def show_section_title(title, description=""):

    st.markdown(
        f"""
        <div class="section-title">{html.escape(title)}</div>
        <div class="section-description">{html.escape(description)}</div>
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


def make_image_canvas(image, canvas_size=(180, 180)):

    contained = ImageOps.contain(
        image.convert("RGB"),
        canvas_size
    )

    canvas = Image.new(
        "RGB",
        canvas_size,
        (245, 242, 241)
    )

    x = (canvas_size[0] - contained.width) // 2
    y = (canvas_size[1] - contained.height) // 2

    canvas.paste(contained, (x, y))

    return canvas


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

    return np.asarray(data["gallery"], dtype=np.float32)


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


# =========================================================
# 7. IMAGE PROCESSING
# =========================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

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

def perform_retrieval(image, model_name, top_k, similarity_method):

    gallery_embeddings = load_embeddings(model_name)
    gallery_index = load_gallery_index()

    if len(gallery_embeddings) != len(gallery_index):
        raise ValueError(
            "Jumlah embedding tidak sama dengan jumlah data gallery index."
        )

    query_feature = extract_feature(image, model_name)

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

    for rank, index in enumerate(sorted_indices[:top_k], start=1):

        row = gallery_index.iloc[index]

        filename = os.path.basename(str(row["relative_path"]))
        label = str(row["label"]).upper()

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": label,
            score_name: float(scores[index])
        })

    return results


# =========================================================
# 9. SIDEBAR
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
            "Overview",
            "Image Retrieval",
            "Experiment Results"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="sidebar-section">SYSTEM INFORMATION</div>
        <div style="color:#E8C66A;font-size:12px;font-weight:800;">
            RADIAL v1.0
        </div>
        <div style="color:#F1DDE2;font-size:10px;font-weight:600;margin-top:6px;line-height:1.8;">
            Platform pencarian gambar Chest X-Ray
            <br>
            CNN · MobileNetV2 · DenseNet121
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 10. OVERVIEW + GALLERY OVERVIEW
# =========================================================

if page == "Overview":

    show_hero(
        "Overview",
        "Mengenal RADIAL, sistem pencarian gambar rontgen dada berdasarkan kemiripan fitur visual menggunakan model deep learning.",
        "RADIAL PLATFORM"
    )

    st.write("")

    show_section_title(
        "System Overview",
        "Ringkasan dataset dan model yang tersedia pada sistem RADIAL."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card("TOTAL GALLERY IMAGES", f"{GALLERY_TOTAL:,}", "Jumlah seluruh gambar")

    with col2:
        metric_card("NORMAL IMAGES", f"{NORMAL_TOTAL:,}", "Gambar kelas NORMAL")

    with col3:
        metric_card("PNEUMONIA IMAGES", f"{PNEUMONIA_TOTAL:,}", "Gambar kelas PNEUMONIA")

    with col4:
        metric_card("FEATURE EXTRACTORS", "3", "Model ekstraksi fitur")

    st.write("")

    show_section_title(
        "About RADIAL",
        "Mengenal fungsi dan tujuan platform."
    )

    left, right = st.columns(2)

    with left:
        info_card(
            "What is RADIAL?",
            "RADIAL merupakan platform pencarian gambar rontgen dada yang menampilkan gambar dengan kemiripan visual tertinggi berdasarkan fitur yang diekstraksi dari gambar masukan."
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

    how_it_works_html = """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
    </style>

    <div style="
        display:grid;
        grid-template-columns:repeat(4,minmax(0,1fr));
        gap:14px;
        font-family:'Manrope',Arial,sans-serif;
        font-weight:600;
        width:100%;
        box-sizing:border-box;
    ">

        <div style="height:158px;box-sizing:border-box;background:#FFFFFF;border:1px solid #EAE3E3;border-radius:16px;padding:18px;">
            <div style="color:#B58D40;font-size:24px;font-weight:800;">01</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">Upload Image</div>
            <div style="color:#76696D;font-size:11px;font-weight:600;line-height:1.7;margin-top:7px;">
                Unggah gambar rontgen dada sebagai gambar masukan.
            </div>
        </div>

        <div style="height:158px;box-sizing:border-box;background:#FFFFFF;border:1px solid #EAE3E3;border-radius:16px;padding:18px;">
            <div style="color:#B58D40;font-size:24px;font-weight:800;">02</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">Feature Extraction</div>
            <div style="color:#76696D;font-size:11px;font-weight:600;line-height:1.7;margin-top:7px;">
                Model mengekstraksi fitur visual dari gambar.
            </div>
        </div>

        <div style="height:158px;box-sizing:border-box;background:#FFFFFF;border:1px solid #EAE3E3;border-radius:16px;padding:18px;">
            <div style="color:#B58D40;font-size:24px;font-weight:800;">03</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">Similarity Comparison</div>
            <div style="color:#76696D;font-size:11px;font-weight:600;line-height:1.7;margin-top:7px;">
                Bandingkan fitur gambar dengan embedding galeri.
            </div>
        </div>

        <div style="height:158px;box-sizing:border-box;background:#FFFFFF;border:1px solid #EAE3E3;border-radius:16px;padding:18px;">
            <div style="color:#B58D40;font-size:24px;font-weight:800;">04</div>
            <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">View Results</div>
            <div style="color:#76696D;font-size:11px;font-weight:600;line-height:1.7;margin-top:7px;">
                Tampilkan gambar dengan kemiripan tertinggi.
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

    st.write("")
    st.divider()

    show_section_title(
        "Gallery Overview",
        "Informasi distribusi dan contoh gambar pada galeri referensi RADIAL."
    )

    gallery_col1, gallery_col2, gallery_col3 = st.columns(3)

    with gallery_col1:
        metric_card("TOTAL IMAGES", f"{GALLERY_TOTAL:,}", "Jumlah seluruh gambar")

    with gallery_col2:
        metric_card("NORMAL", f"{NORMAL_TOTAL:,}", "Gambar kelas NORMAL")

    with gallery_col3:
        metric_card("PNEUMONIA", f"{PNEUMONIA_TOTAL:,}", "Gambar kelas PNEUMONIA")

    st.write("")

    show_section_title(
        "Class Distribution",
        "Perbandingan jumlah gambar pada setiap kelas."
    )

    distribution_df = pd.DataFrame({
        "Class": ["NORMAL", "PNEUMONIA"],
        "Images": [NORMAL_TOTAL, PNEUMONIA_TOTAL]
    })

    chart_col, detail_col = st.columns([1.2, 1])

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
                <div style="color:#34764A;font-size:25px;font-weight:800;">{normal_percentage:.2f}%</div>
                <div class="info-card-text">{NORMAL_TOTAL:,} gambar</div>
                <hr>
                <div class="info-card-title">PNEUMONIA</div>
                <div style="color:#A96432;font-size:25px;font-weight:800;">{pneumonia_percentage:.2f}%</div>
                <div class="info-card-text">{PNEUMONIA_TOTAL:,} gambar</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    show_section_title(
        "Gallery Image Samples",
        "Contoh gambar dari masing-masing kelas pada galeri."
    )

    try:

        index_df = load_gallery_index()

        sample_cols = st.columns(2)

        for col, label, count in zip(
            sample_cols,
            ["NORMAL", "PNEUMONIA"],
            [NORMAL_TOTAL, PNEUMONIA_TOTAL]
        ):

            with col:

                with st.container(border=True):

                    st.markdown(
                        f"""
                        <div style="color:#761F36;font-size:14px;font-weight:800;">
                            {label}
                        </div>
                        <div style="color:#95868A;font-size:11px;font-weight:600;margin-bottom:12px;">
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

                        sample_canvas = make_image_canvas(
                            sample_image,
                            (160, 160)
                        )

                        st.image(
                            sample_canvas,
                            width=160
                        )

                        st.caption(sample_filename)

                    else:
                        st.info("Contoh gambar belum tersedia.")

    except Exception as error:

        st.warning(
            f"Data galeri belum dapat dimuat: {error}"
        )

    st.write("")

    info_card(
        "Dataset Information",
        "Galeri terdiri dari gambar kelas NORMAL dan PNEUMONIA. Setiap gambar memiliki informasi indeks pada gallery_index.csv dan embedding fitur yang digunakan dalam proses pencarian gambar."
    )


# =========================================================
# 11. IMAGE RETRIEVAL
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

    with st.container(border=True):

        st.markdown(
            """
            <div style="color:#761F36;font-size:17px;font-weight:800;margin-bottom:4px;">
                Upload Query Image
            </div>
            <div style="color:#887C80;font-size:12px;font-weight:600;margin-bottom:12px;">
                Pilih gambar Chest X-Ray untuk memulai pencarian.
            </div>
            """,
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Pilih gambar Chest X-Ray",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="query_image_uploader"
        )

        st.write("")

        query_image = None

        if uploaded_file is not None:

            image_bytes = uploaded_file.getvalue()

            try:

                query_image = Image.open(
                    BytesIO(image_bytes)
                ).convert("RGB")

                preview_col, file_info_col = st.columns([1, 2])

                with preview_col:

                    preview_image = query_image.copy()
                    preview_image.thumbnail((260, 260))

                    st.image(
                        preview_image,
                        width=230
                    )

                with file_info_col:

                    st.markdown(
                        f"""
                        <div style="color:#761F36;font-size:14px;font-weight:800;margin-top:10px;">
                            Gambar berhasil diunggah
                        </div>
                        <div style="color:#76696D;font-size:12px;font-weight:600;margin-top:8px;line-height:1.8;">
                            <b>Nama file:</b> {html.escape(uploaded_file.name)}
                            <br>
                            <b>Ukuran gambar:</b> {query_image.width} × {query_image.height} px
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            except Exception as error:

                st.error(f"Gambar tidak dapat dibaca: {error}")

        else:

            st.markdown(
                """
                <div style="
                    border:1.5px dashed #CDB9BF;
                    border-radius:14px;
                    background:#FAF7F7;
                    padding:22px 15px;
                    text-align:center;
                ">
                    <div style="font-size:25px;color:#761F36;margin-bottom:7px;">+</div>
                    <div style="font-size:13px;font-weight:700;color:#761F36;">
                        No image selected
                    </div>
                    <div style="font-size:11px;font-weight:600;color:#95868A;margin-top:5px;">
                        Preview gambar akan muncul setelah gambar dipilih.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.write("")

        find_clicked = st.button(
            "Find Similar Images",
            use_container_width=True,
            disabled=query_image is None
        )

    if "retrieval_results" not in st.session_state:
        st.session_state.retrieval_results = None

    if "retrieval_signature" not in st.session_state:
        st.session_state.retrieval_signature = None

    if uploaded_file is not None and query_image is not None:

        image_bytes = uploaded_file.getvalue()
        image_hash = hashlib.md5(image_bytes).hexdigest()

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

                    results = perform_retrieval(
                        query_image,
                        selected_model,
                        top_k,
                        similarity_method
                    )

                    st.session_state.retrieval_results = results
                    st.session_state.retrieval_signature = current_signature

            except Exception as error:

                st.error(f"Retrieval gagal: {error}")

        results = st.session_state.retrieval_results

        if (
            results is not None
            and st.session_state.retrieval_signature == current_signature
        ):

            st.write("")

            show_section_title(
                "Retrieval Results",
                f"Menampilkan {len(results)} gambar dengan kemiripan visual tertinggi."
            )

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:
                metric_card("FEATURE EXTRACTOR", selected_model, "Model yang digunakan")

            with result_col2:
                metric_card(
                    "SIMILARITY METHOD",
                    "Cosine" if similarity_method == "Cosine Similarity" else "Euclidean",
                    similarity_method
                )

            with result_col3:
                metric_card("RETRIEVED IMAGES", len(results), "Jumlah gambar ditemukan")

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

                                result_canvas = make_image_canvas(
                                    gallery_image,
                                    (180, 180)
                                )

                                st.image(
                                    result_canvas,
                                    width=180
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
                                <div style="color:#761F36;font-size:12px;font-weight:800;margin-top:9px;">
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
                                <div style="font-size:12px;font-weight:700;color:#51464A;margin-top:5px;">
                                    {score_label}: {score_text}
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                            st.markdown(
                                f"""
                                <div style="font-size:10px;font-weight:600;color:#96898D;margin-top:7px;overflow-wrap:anywhere;min-height:32px;">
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

                results_df["Distance"] = results_df["Distance"].round(4)

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = results_df.to_csv(index=False).encode("utf-8")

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
            background:#F7F0DE;
            border:1px solid #EDE1C2;
            padding:14px 17px;
            border-radius:14px;
            color:#78632B;
            font-size:11px;
            font-weight:600;
            line-height:1.8;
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
# 12. EXPERIMENT RESULTS
# =========================================================

elif page == "Experiment Results":

    show_hero(
        "Experiment Results",
        "Hasil evaluasi dan perbandingan performa model berdasarkan eksperimen penelitian.",
        "MODEL EVALUATION"
    )

    st.write("")

    show_section_title(
        "Experiment Overview",
        "Ringkasan pengujian tiga model dengan dua metode pengukuran kemiripan."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "FEATURE EXTRACTORS",
            "3",
            "CNN, MobileNetV2, DenseNet121"
        )

    with col2:
        metric_card(
            "SIMILARITY METHODS",
            "2",
            "Cosine dan Euclidean"
        )

    with col3:
        metric_card(
            "EXPERIMENT CONFIGURATIONS",
            "7",
            "Termasuk Random Baseline"
        )

    st.write("")

    show_section_title(
        "Overall Performance",
        "Perbandingan hasil evaluasi seluruh konfigurasi eksperimen."
    )

    st.dataframe(
        experiment_results.style.format({
            "P@1": "{:.4f}",
            "P@5": "{:.4f}",
            "P@10": "{:.4f}",
            "P@20": "{:.4f}",
            "mAP@10": "{:.4f}",
            "mAP": "{:.4f}",
            "Macro P@10": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Experiment Results",
        data=experiment_results.to_csv(index=False).encode("utf-8"),
        file_name="radial_original_experiment_results.csv",
        mime="text/csv"
    )

    st.write("")

    show_section_title(
        "Similarity Method Comparison",
        "Perbandingan hasil Cosine Similarity dan Euclidean Distance."
    )

    cosine_data = experiment_results[
        experiment_results["Similarity Method"] == "Cosine"
    ].copy()

    euclidean_data = experiment_results[
        experiment_results["Similarity Method"] == "Euclidean"
    ].copy()

    cosine_data = cosine_data[
        cosine_data["Model"] != "Random Baseline"
    ]

    cosine_chart_col, euclidean_chart_col = st.columns(2)

    with cosine_chart_col:

        st.markdown("**Cosine Similarity**")

        cosine_macro = cosine_data.set_index("Model")[["Macro P@10"]]

        st.bar_chart(
            cosine_macro,
            color="#761F36"
        )

        st.caption(
            "Nilai lebih tinggi menunjukkan performa Macro Precision@10 yang lebih baik."
        )

    with euclidean_chart_col:

        st.markdown("**Euclidean Distance**")

        euclidean_macro = euclidean_data.set_index("Model")[["Macro P@10"]]

        st.bar_chart(
            euclidean_macro,
            color="#B66B31"
        )

        st.caption(
            "Nilai lebih tinggi menunjukkan performa Macro Precision@10 yang lebih baik."
        )

    st.write("")

    map_col1, map_col2 = st.columns(2)

    with map_col1:

        st.markdown("**mAP@10 – Cosine Similarity**")

        st.bar_chart(
            cosine_data.set_index("Model")[["mAP@10"]],
            color="#761F36"
        )

    with map_col2:

        st.markdown("**mAP@10 – Euclidean Distance**")

        st.bar_chart(
            euclidean_data.set_index("Model")[["mAP@10"]],
            color="#B66B31"
        )

    st.write("")

    show_section_title(
        "Class-Based Evaluation",
        "Perbandingan Precision@10 untuk kelas NORMAL dan PNEUMONIA pada Cosine Similarity."
    )

    class_chart = class_results[
        class_results["Model"] != "Random Baseline"
    ].set_index("Model")[["NORMAL", "PNEUMONIA"]]

    st.bar_chart(
        class_chart,
        color=["#761F36", "#D9A441"]
    )

    st.dataframe(
        class_results.style.format({
            "NORMAL": "{:.4f}",
            "PNEUMONIA": "{:.4f}",
            "Macro P@10": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.write("")

    show_section_title(
        "Computational Performance",
        "Perbandingan waktu ekstraksi fitur dan waktu pencarian."
    )

    time_col1, time_col2 = st.columns(2)

    with time_col1:

        st.markdown("**Feature Extraction Time**")

        extraction_chart = extraction_time.set_index("Model")

        st.bar_chart(
            extraction_chart,
            color="#761F36"
        )

        st.caption(
            "Waktu ekstraksi fitur gallery dan query dalam detik."
        )

    with time_col2:

        st.markdown("**Search Time**")

        search_chart = search_time.set_index("Model")

        st.bar_chart(
            search_chart,
            color="#B66B31"
        )

        st.caption(
            "Waktu pencarian per query pada Cosine Similarity dalam milidetik."
        )

    st.write("")

    show_section_title(
        "Key Findings",
        "Ringkasan temuan berdasarkan hasil pengujian."
    )

    finding1, finding2 = st.columns(2)

    with finding1:

        info_card(
            "Best Cosine Performance",
            "DenseNet121 memperoleh Macro P@10 tertinggi sebesar 0,7884 dan mAP@10 sebesar 0,7843 pada Cosine Similarity."
        )

    with finding2:

        info_card(
            "Best Euclidean Performance",
            "MobileNetV2 memperoleh Macro P@10 sebesar 0,7984 dan mAP@10 sebesar 0,7900 pada Euclidean Distance."
        )

    st.write("")

    finding3, finding4 = st.columns(2)

    with finding3:

        info_card(
            "Feature Extraction Efficiency",
            "CNN membutuhkan waktu ekstraksi 46,1 detik, sedangkan MobileNetV2 47,4 detik dan DenseNet121 96,5 detik."
        )

    with finding4:

        info_card(
            "Search Efficiency",
            "CNN memiliki waktu pencarian paling cepat pada pengujian Cosine Similarity, yaitu 0,5094 milidetik per query."
        )

    st.write("")

    st.markdown(
        """
        <div style="
            background:#F7F0DE;
            border:1px solid #EDE1C2;
            padding:14px 17px;
            border-radius:14px;
            color:#78632B;
            font-size:11px;
            font-weight:600;
            line-height:1.8;
        ">
            <b>Evaluation Note</b><br>
            Evaluasi dilakukan berdasarkan kesamaan label kelas antara
            gambar query dan gallery. Hasil eksperimen digunakan untuk
            mengukur kualitas pencarian gambar, bukan kemampuan diagnosis medis.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 13. FOOTER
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
