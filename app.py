
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib
import time
import html

from io import BytesIO
from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PAGE CONFIG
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

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

GALLERY_TOTAL = 5217
MODEL_TOTAL = 3


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* =========================================
   COLOR SYSTEM
========================================= */

:root {
    --maroon: #761F36;
    --maroon-dark: #5E162A;
    --maroon-light: #F5E9ED;
    --maroon-border: #E8D4DB;

    --yellow: #F2C94C;
    --yellow-light: #FFF7DC;

    --page: #F7F6F5;
    --white: #FFFFFF;

    --text: #30272B;
    --muted: #81767B;
    --border: #EAE4E5;

    --green: #23845A;
    --orange: #B76B27;
}


/* =========================================
   GLOBAL
========================================= */

html, body, [data-testid="stAppViewContainer"] {
    background: var(--page);
    color: var(--text);
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3, p {
    color: var(--text);
}

[data-testid="stAppViewContainer"] .main {
    background: var(--page);
}


/* =========================================
   SIDEBAR
========================================= */

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.5rem 1rem;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--text);
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 5px 25px 5px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 23px;
}

.sidebar-logo-icon {
    background: var(--maroon);
    color: white;
    width: 48px;
    height: 48px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
    flex-shrink: 0;
}

.sidebar-brand-title {
    font-size: 24px;
    font-weight: 900;
    letter-spacing: 1.5px;
    color: var(--maroon);
    line-height: 1.2;
}

.sidebar-brand-subtitle {
    color: #998A90;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-top: 4px;
}

.sidebar-section {
    color: #9A858D;
    font-size: 10px;
    font-weight: 850;
    letter-spacing: 1.5px;
    margin: 23px 0 10px 3px;
}

.sidebar-active {
    display: flex;
    align-items: center;
    gap: 11px;
    background: var(--maroon-light);
    border: 1px solid var(--maroon-border);
    color: var(--maroon);
    border-radius: 11px;
    padding: 12px 14px;
    font-size: 13px;
    font-weight: 800;
}

.sidebar-active-icon {
    font-size: 17px;
}

.sidebar-note {
    background: #FAF7F7;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px;
    color: #71636A;
    font-size: 11px;
    line-height: 1.8;
}

.sidebar-note strong {
    color: var(--maroon);
}

.sidebar-footer {
    background: var(--yellow-light);
    border: 1px solid #F0E1AA;
    padding: 12px;
    border-radius: 10px;
    font-size: 10px;
    line-height: 1.7;
    color: #79652C;
}


/* =========================================
   INPUTS
========================================= */

.stSelectbox label,
.stFileUploader label {
    color: var(--text) !important;
    font-weight: 750 !important;
    font-size: 12px !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    border-radius: 10px;
    border: 1px solid #DED1D5;
    background: white;
    min-height: 43px;
}

.stSelectbox div[data-baseweb="select"] > div:hover {
    border-color: var(--maroon);
}

[data-testid="stFileUploader"] {
    background: #FFFCF5;
    border: 1.5px dashed #C9A5B0;
    border-radius: 13px;
    padding: 13px;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--maroon);
    background: #FFF9F3;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] button {
    border-radius: 8px;
    border: 1px solid var(--maroon);
    color: var(--maroon);
    font-weight: 700;
}


/* =========================================
   HERO
========================================= */

.hero {
    background: linear-gradient(
        115deg,
        #5E162A 0%,
        #761F36 65%,
        #913B53 100%
    );
    border-radius: 20px;
    padding: 37px 40px;
    color: white;
    position: relative;
    overflow: hidden;
    min-height: 245px;
    box-shadow: 0 8px 24px rgba(94, 22, 42, 0.13);
}

.hero::before {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    border-radius: 50%;
    border: 35px solid rgba(255,255,255,0.045);
    right: 70px;
    top: -95px;
}

.hero::after {
    content: "";
    position: absolute;
    width: 170px;
    height: 170px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.13);
    right: -35px;
    bottom: -100px;
}

.hero-eyebrow {
    color: var(--yellow);
    font-size: 11px;
    font-weight: 850;
    letter-spacing: 2px;
    margin-bottom: 14px;
    position: relative;
    z-index: 1;
}

.hero-title {
    font-size: 37px;
    font-weight: 900;
    line-height: 1.2;
    color: white !important;
    margin-bottom: 12px;
    position: relative;
    z-index: 1;
}

.hero-description {
    font-size: 13px;
    color: #F5E7EA !important;
    line-height: 1.8;
    max-width: 620px;
    position: relative;
    z-index: 1;
}

.hero-tag {
    display: inline-block;
    background: rgba(242,201,76,0.15);
    color: #F9DA76;
    border: 1px solid rgba(242,201,76,0.45);
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-top: 17px;
    position: relative;
    z-index: 1;
}


/* =========================================
   SECTION HEADINGS
========================================= */

.section-heading {
    font-size: 20px;
    font-weight: 850;
    color: #38262D;
    margin: 29px 0 5px 0;
}

.section-caption {
    font-size: 12px;
    color: #8B8085;
    margin-bottom: 17px;
    line-height: 1.6;
}

.section-line {
    width: 43px;
    height: 4px;
    background: var(--yellow);
    border-radius: 10px;
    margin: 8px 0 12px 0;
}


/* =========================================
   STATISTICS
========================================= */

.stat-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px 20px;
    min-height: 125px;
    box-shadow: 0 3px 13px rgba(50,20,30,0.025);
    position: relative;
    overflow: hidden;
}

.stat-card::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 5px;
    height: 100%;
    background: var(--yellow);
}

.stat-icon {
    width: 32px;
    height: 32px;
    background: var(--maroon-light);
    color: var(--maroon);
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    margin-bottom: 10px;
}

.stat-label {
    color: #887C81;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.7px;
    margin-bottom: 6px;
}

.stat-value {
    color: var(--maroon);
    font-size: 29px;
    font-weight: 900;
    line-height: 1.1;
}

.stat-description {
    color: #A0969A;
    font-size: 10px;
    margin-top: 6px;
}


/* =========================================
   PANELS
========================================= */

.panel {
    background: white;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 21px;
    box-shadow: 0 3px 13px rgba(50,20,30,0.025);
}

.panel-heading {
    color: #3A2930;
    font-size: 15px;
    font-weight: 850;
    margin-bottom: 5px;
}

.panel-description {
    color: #95898E;
    font-size: 11px;
    line-height: 1.6;
    margin-bottom: 15px;
}

.panel-number {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--maroon);
    color: white;
    border-radius: 8px;
    min-width: 28px;
    height: 27px;
    font-size: 11px;
    font-weight: 850;
    margin-right: 8px;
}


/* =========================================
   BUTTONS
========================================= */

.stButton > button {
    background: var(--maroon);
    color: white;
    border: 1px solid var(--maroon);
    border-radius: 11px;
    font-weight: 800;
    min-height: 46px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: var(--maroon-dark);
    border-color: var(--maroon-dark);
    color: white;
    transform: translateY(-1px);
}

.stButton > button:disabled {
    background: #C7B9BE;
    border-color: #C7B9BE;
    color: white;
}

.stDownloadButton > button {
    background: var(--yellow-light);
    color: var(--maroon);
    border: 1px solid #EBD998;
    border-radius: 10px;
    font-weight: 800;
    min-height: 42px;
}

.stDownloadButton > button:hover {
    background: var(--yellow);
    color: var(--maroon-dark);
    border-color: var(--yellow);
}


/* =========================================
   INFO BOXES
========================================= */

.info-box {
    background: var(--yellow-light);
    border: 1px solid #F0DFA8;
    border-left: 5px solid var(--yellow);
    padding: 15px 18px;
    border-radius: 11px;
    color: #6C5B2F;
    font-size: 11px;
    line-height: 1.8;
}

.info-box strong {
    color: var(--maroon);
}

.ready-box {
    background: var(--maroon-light);
    border: 1px solid var(--maroon-border);
    border-left: 5px solid var(--maroon);
    padding: 15px 18px;
    border-radius: 11px;
    color: #69545D;
    font-size: 11px;
    line-height: 1.8;
}


/* =========================================
   CONFIG CARD
========================================= */

.config-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px;
    text-align: center;
    min-height: 91px;
}

.config-label {
    font-size: 9px;
    color: #93878C;
    font-weight: 750;
    letter-spacing: 1px;
}

.config-value {
    font-size: 16px;
    font-weight: 900;
    color: var(--maroon);
    margin: 5px 0;
}

.config-detail {
    font-size: 10px;
    color: #91858A;
}


/* =========================================
   RESULTS
========================================= */

.result-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px;
    margin-top: 7px;
    min-height: 115px;
}

.result-rank {
    display: inline-block;
    background: var(--maroon-light);
    color: var(--maroon);
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 10px;
    font-weight: 850;
    margin-bottom: 9px;
}

.result-label {
    display: inline-block;
    font-size: 10px;
    font-weight: 850;
    border-radius: 6px;
    padding: 5px 8px;
}

.normal-label {
    color: #237C56;
    background: #E8F5EE;
}

.pneumonia-label {
    color: #A85A21;
    background: #FFF0E3;
}

.result-score {
    color: var(--maroon);
    font-size: 20px;
    font-weight: 900;
    margin-top: 8px;
}

.result-score-caption {
    color: #A1979B;
    font-size: 9px;
    margin-top: 2px;
}


/* =========================================
   METRICS
========================================= */

[data-testid="stMetric"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 15px 17px;
    box-shadow: 0 3px 10px rgba(50,20,30,0.02);
}

[data-testid="stMetricLabel"] {
    color: #81757B !important;
    font-size: 11px !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"] {
    color: var(--maroon) !important;
    font-size: 24px !important;
    font-weight: 900 !important;
}


/* =========================================
   DATAFRAME
========================================= */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 11px;
    overflow: hidden;
}


/* =========================================
   ALERTS
========================================= */

[data-testid="stAlert"] {
    border-radius: 10px;
}


/* =========================================
   FOOTER
========================================= */

.footer {
    text-align: center;
    color: #9A8F93;
    font-size: 10px;
    line-height: 1.8;
    padding: 25px 0 5px 0;
}

.footer-brand {
    color: var(--maroon);
    font-size: 13px;
    font-weight: 900;
    letter-spacing: 1.5px;
}

hr {
    border-color: var(--border);
}


/* =========================================
   RESPONSIVE
========================================= */

@media (max-width: 768px) {

    .hero {
        padding: 27px 23px;
        min-height: auto;
    }

    .hero-title {
        font-size: 28px;
    }

    .hero-description {
        font-size: 12px;
    }

    .block-container {
        padding-top: 1rem;
    }

}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD MODEL
# =========================================================

@st.cache_resource
def load_model(model_name):

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILES[model_name],
        repo_type="dataset"
    )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model


# =========================================================
# 5. LOAD EMBEDDINGS
# =========================================================

@st.cache_data
def load_embeddings(model_name):

    embedding_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=EMBEDDING_FILES[model_name],
        repo_type="dataset"
    )

    with np.load(embedding_path) as data:

        gallery_embeddings = np.asarray(
            data["gallery"],
            dtype=np.float32
        )

    return gallery_embeddings


# =========================================================
# 6. LOAD GALLERY INDEX
# =========================================================

@st.cache_data
def load_gallery_index():

    index_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=GALLERY_INDEX_FILE,
        repo_type="dataset"
    )

    return pd.read_csv(index_path)


# =========================================================
# 7. LOAD GALLERY IMAGE
# =========================================================

@st.cache_data
def load_gallery_image(label, filename):

    image_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"gallery/{label}/{filename}",
        repo_type="dataset"
    )

    with Image.open(image_path) as image:

        return image.convert("RGB")


# =========================================================
# 8. PREPROCESS IMAGE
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

    # CNN extractor sudah memiliki Rescaling layer.
    # Tidak dilakukan scaling tambahan.

    return image_array


# =========================================================
# 9. EXTRACT FEATURE
# =========================================================

def extract_feature(image, model, model_name):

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
# 10. PERFORM RETRIEVAL
# =========================================================

def perform_retrieval(image, model_name, top_k):

    model = load_model(model_name)

    gallery_embeddings = load_embeddings(model_name)

    gallery_index = load_gallery_index()

    if len(gallery_embeddings) != len(gallery_index):

        raise ValueError(
            "Jumlah embedding tidak sama dengan jumlah data gallery."
        )

    query_feature = extract_feature(
        image,
        model,
        model_name
    )

    similarity_scores = cosine_similarity(
        query_feature,
        gallery_embeddings
    )[0]

    top_indices = np.argsort(
        similarity_scores
    )[::-1][:top_k]

    results = []

    for rank, index in enumerate(top_indices, start=1):

        row = gallery_index.iloc[index]

        filename = str(row["relative_path"]).split("/")[-1]

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": row["label"],
            "Similarity": float(similarity_scores[index])
        })

    return results


# =========================================================
# 11. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">

        <div class="sidebar-logo-icon">🩻</div>

        <div>
            <div class="sidebar-brand-title">RADIAL</div>
            <div class="sidebar-brand-subtitle">
                RADIOLOGY IMAGE RETRIEVAL
            </div>
        </div>

    </div>
    """, unsafe_allow_html=True)


    st.markdown(
        '<div class="sidebar-section">MAIN MENU</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-active">
        <span class="sidebar-active-icon">◈</span>
        Dashboard
    </div>
    """, unsafe_allow_html=True)


    st.markdown(
        '<div class="sidebar-section">RETRIEVAL SETTINGS</div>',
        unsafe_allow_html=True
    )

    selected_model = st.selectbox(
        "Feature Extractor",
        ["CNN", "MobileNetV2", "DenseNet121"],
        index=0
    )

    top_k = st.selectbox(
        "Number of Results (Top-K)",
        [5, 10],
        index=0
    )


    st.markdown(
        '<div class="sidebar-section">AVAILABLE MODELS</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-note">
        <strong>01 · CNN</strong><br>
        Convolutional Neural Network<br><br>

        <strong>02 · MobileNetV2</strong><br>
        Lightweight Feature Extractor<br><br>

        <strong>03 · DenseNet121</strong><br>
        Densely Connected CNN
    </div>
    """, unsafe_allow_html=True)


    st.markdown(
        '<div class="sidebar-section">GALLERY INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-note">
        <strong>5,217 X-Ray Images</strong><br><br>

        <span style="color:#23845A;font-weight:800;">
        ● NORMAL
        </span>
        &nbsp; 1,341 images<br>

        <span style="color:#B76B27;font-weight:800;">
        ● PNEUMONIA
        </span>
        &nbsp; 3,876 images<br><br>

        <span style="color:#998B91;">
        Two categories are available in
        the image retrieval gallery.
        </span>
    </div>
    """, unsafe_allow_html=True)


    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-footer">
        <strong>RADIAL PLATFORM</strong><br>
        Chest X-Ray Image Retrieval<br>
        Academic Project · Version 1.0
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 12. MAIN HEADER
# =========================================================

st.markdown("""
<div class="hero">

    <div class="hero-eyebrow">
        RADIOLOGY IMAGE ANALYSIS PLATFORM
    </div>

    <div class="hero-title">
        Chest X-Ray<br>
        Image Retrieval
    </div>

    <div class="hero-description">
        Discover visually similar chest X-ray images using
        deep learning feature extraction and cosine similarity.
        Upload an image and explore its closest matches
        from the existing image gallery.
    </div>

    <div class="hero-tag">
        DEEP LEARNING &nbsp; · &nbsp; IMAGE RETRIEVAL
    </div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 13. GALLERY OVERVIEW
# =========================================================

st.markdown("""
<div class="section-heading">
    Gallery Overview
</div>

<div class="section-line"></div>

<div class="section-caption">
    Overview of the available image retrieval resources and
    feature extraction models.
</div>
""", unsafe_allow_html=True)


stat1, stat2, stat3 = st.columns(3, gap="medium")


with stat1:

    st.markdown("""
    <div class="stat-card">

        <div class="stat-icon">▦</div>

        <div class="stat-label">
            TOTAL GALLERY IMAGES
        </div>

        <div class="stat-value">
            5,217
        </div>

        <div class="stat-description">
            Available chest X-ray images
        </div>

    </div>
    """, unsafe_allow_html=True)


with stat2:

    st.markdown("""
    <div class="stat-card">

        <div class="stat-icon">◈</div>

        <div class="stat-label">
            FEATURE EXTRACTORS
        </div>

        <div class="stat-value">
            03
        </div>

        <div class="stat-description">
            CNN · MobileNetV2 · DenseNet121
        </div>

    </div>
    """, unsafe_allow_html=True)


with stat3:

    st.markdown("""
    <div class="stat-card">

        <div class="stat-icon">▣</div>

        <div class="stat-label">
            IMAGE CATEGORIES
        </div>

        <div class="stat-value">
            02
        </div>

        <div class="stat-description">
            NORMAL · PNEUMONIA
        </div>

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 14. IMAGE RETRIEVAL SECTION
# =========================================================

st.markdown("""
<div class="section-heading">
    Image Retrieval
</div>

<div class="section-line"></div>

<div class="section-caption">
    Upload a chest X-ray image to find visually similar images
    from the existing gallery.
</div>
""", unsafe_allow_html=True)


upload_col, preview_col = st.columns(
    [1, 1],
    gap="large"
)


uploaded_file = None
uploaded_image = None


# ---------------------------------------------------------
# UPLOAD IMAGE
# ---------------------------------------------------------

with upload_col:

    st.markdown("""
    <div class="panel">

        <div class="panel-heading">
            <span class="panel-number">01</span>
            Upload Image
        </div>

        <div class="panel-description">
            Select a chest X-ray image from your device.
            Supported formats: JPG, JPEG, PNG.
        </div>

    </div>
    """, unsafe_allow_html=True)


    uploaded_file = st.file_uploader(
        "Choose X-ray image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )


    if uploaded_file is not None:

        try:

            uploaded_image = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.success("Image uploaded successfully.")

        except Exception:

            st.error("Unable to read the uploaded image.")

            uploaded_image = None


# ---------------------------------------------------------
# IMAGE PREVIEW
# ---------------------------------------------------------

with preview_col:

    st.markdown("""
    <div class="panel">

        <div class="panel-heading">
            <span class="panel-number">02</span>
            Image Preview
        </div>

        <div class="panel-description">
            Review your selected image before starting
            the retrieval process.
        </div>

    </div>
    """, unsafe_allow_html=True)


    if uploaded_image is not None:

        st.image(
            uploaded_image,
            caption=uploaded_file.name,
            use_container_width=True
        )

    else:

        st.markdown("""
        <div style="
            background:#FFFCF7;
            border:1.5px dashed #D8BBC3;
            border-radius:14px;
            min-height:235px;
            display:flex;
            flex-direction:column;
            align-items:center;
            justify-content:center;
            text-align:center;
            color:#9B8B91;
            padding:20px;">

            <div style="
                font-size:43px;
                margin-bottom:12px;">
                🩻
            </div>

            <div style="
                color:#761F36;
                font-size:14px;
                font-weight:800;">
                No Image Selected
            </div>

            <div style="
                font-size:11px;
                margin-top:7px;">
                Your uploaded X-ray image will appear here.
            </div>

        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 15. RETRIEVAL CONFIGURATION
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)


action_col, setting_col = st.columns(
    [1.8, 1],
    gap="medium"
)


with action_col:

    st.markdown("""
    <div class="ready-box">

        <strong style="color:#761F36;font-size:13px;">
            Ready to Retrieve?
        </strong>

        <br>

        The system will extract image features and compare
        them against the gallery using cosine similarity.

        <br>

        Upload an image first to activate the retrieval button.

    </div>
    """, unsafe_allow_html=True)


with setting_col:

    st.markdown(
        f"""
        <div class="config-card">

            <div class="config-label">
                CURRENT CONFIGURATION
            </div>

            <div class="config-value">
                {html.escape(selected_model)}
            </div>

            <div class="config-detail">
                Top-{top_k} · Cosine Similarity
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


st.markdown("<br>", unsafe_allow_html=True)


run_button = st.button(
    "⌕   FIND SIMILAR X-RAY IMAGES",
    type="primary",
    use_container_width=True,
    disabled=uploaded_image is None
)


# =========================================================
# 16. SESSION SIGNATURE
# =========================================================

if uploaded_image is not None:

    image_bytes = uploaded_file.getvalue()

    image_hash = hashlib.md5(
        image_bytes
    ).hexdigest()

    current_signature = (
        image_hash,
        selected_model,
        top_k
    )

else:

    current_signature = None


# =========================================================
# 17. EXECUTE RETRIEVAL
# =========================================================

if run_button and uploaded_image is not None:

    try:

        with st.spinner(
            f"Searching similar images using {selected_model}..."
        ):

            start_time = time.time()

            retrieval_results = perform_retrieval(
                uploaded_image,
                selected_model,
                top_k
            )

            elapsed_time = time.time() - start_time

            st.session_state["retrieval_results"] = retrieval_results

            st.session_state["retrieval_signature"] = current_signature

            st.session_state["retrieval_time"] = elapsed_time


        st.success(
            "Image retrieval completed successfully!"
        )


    except Exception as error:

        st.error(
            f"An error occurred during retrieval: {error}"
        )


# =========================================================
# 18. DISPLAY RETRIEVAL RESULTS
# =========================================================

if (
    current_signature is not None
    and st.session_state.get("retrieval_signature") == current_signature
):

    results = st.session_state["retrieval_results"]

    retrieval_time = st.session_state["retrieval_time"]


    st.markdown("---")


    st.markdown("""
    <div class="section-heading">
        Retrieval Results
    </div>

    <div class="section-line"></div>

    <div class="section-caption">
        Images are ranked according to their cosine similarity
        with the uploaded query image.
    </div>
    """, unsafe_allow_html=True)


    # -----------------------------------------------------
    # RETRIEVAL METRICS
    # -----------------------------------------------------

    metric1, metric2, metric3 = st.columns(3, gap="medium")


    with metric1:

        st.metric(
            "Retrieved Images",
            len(results)
        )


    with metric2:

        st.metric(
            "Feature Extractor",
            selected_model
        )


    with metric3:

        st.metric(
            "Processing Time",
            f"{retrieval_time:.2f} sec"
        )


    st.markdown("<br>", unsafe_allow_html=True)


    # -----------------------------------------------------
    # SIMILAR IMAGE GALLERY
    # -----------------------------------------------------

    st.markdown("""
    <div class="panel-heading">
        Similar Image Gallery
    </div>

    <div class="section-caption">
        Top-ranked images retrieved from the gallery.
        Higher similarity scores indicate greater feature similarity.
    </div>
    """, unsafe_allow_html=True)


    # Five cards per row.
    # Top-10 automatically becomes two rows.

    for start in range(0, len(results), 5):

        result_row = results[start:start + 5]

        result_columns = st.columns(
            5,
            gap="medium"
        )


        for column, result in zip(result_columns, result_row):

            with column:

                try:

                    result_image = load_gallery_image(
                        result["Label"],
                        result["Filename"]
                    )


                    st.image(
                        result_image,
                        use_container_width=True
                    )


                    label_class = (
                        "normal-label"
                        if result["Label"] == "NORMAL"
                        else "pneumonia-label"
                    )


                    st.markdown(
                        f"""
                        <div class="result-card">

                            <div class="result-rank">
                                RANK #{result['Rank']}
                            </div>

                            <div>
                                <span class="result-label {label_class}">
                                    {html.escape(str(result['Label']))}
                                </span>
                            </div>

                            <div class="result-score">
                                {result['Similarity'] * 100:.2f}%
                            </div>

                            <div class="result-score-caption">
                                COSINE SIMILARITY
                            </div>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                except Exception as error:

                    st.warning(
                        f"Unable to load image: {error}"
                    )


    # =====================================================
    # 19. DETAILED RESULTS
    # =====================================================

    st.markdown("<br>", unsafe_allow_html=True)


    st.markdown("""
    <div class="section-heading">
        Detailed Results
    </div>

    <div class="section-line"></div>

    <div class="section-caption">
        Detailed information about the retrieved images,
        including rank, category, and similarity score.
    </div>
    """, unsafe_allow_html=True)


    results_df = pd.DataFrame(results)


    results_df["Similarity (%)"] = (
        results_df["Similarity"] * 100
    ).round(2)


    display_df = results_df[
        [
            "Rank",
            "Filename",
            "Label",
            "Similarity (%)"
        ]
    ]


    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={

            "Rank": st.column_config.NumberColumn(
                "Rank",
                width="small"
            ),

            "Filename": st.column_config.TextColumn(
                "Image Filename",
                width="large"
            ),

            "Label": st.column_config.TextColumn(
                "Category",
                width="medium"
            ),

            "Similarity (%)": st.column_config.ProgressColumn(
                "Similarity",
                format="%.2f%%",
                min_value=0,
                max_value=100
            )

        }
    )


    # =====================================================
    # 20. DOWNLOAD RESULTS
    # =====================================================

    st.markdown("<br>", unsafe_allow_html=True)


    csv_data = display_df.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(
        label="↓   DOWNLOAD RETRIEVAL RESULTS (CSV)",
        data=csv_data,
        file_name="radial_retrieval_results.csv",
        mime="text/csv",
        use_container_width=True
    )


    # =====================================================
    # 21. IMPORTANT INFORMATION
    # =====================================================

    st.markdown("<br>", unsafe_allow_html=True)


    st.markdown("""
    <div class="info-box">

        <strong>IMPORTANT NOTE</strong>

        <br>

        The similarity score represents the feature similarity
        between the uploaded query image and the retrieved
        gallery image.

        It does not represent diagnostic confidence and should
        not be interpreted as a medical diagnosis.

    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 22. FOOTER
# =========================================================

st.markdown("""
<div class="footer">

    <hr>

    <div class="footer-brand">
        RADIAL
    </div>

    Chest X-Ray Image Retrieval Platform

    <br>

    Powered by Deep Learning & Cosine Similarity

    <br><br>

    Developed for Academic and Research Purposes.

</div>
""", unsafe_allow_html=True)
