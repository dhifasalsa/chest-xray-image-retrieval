
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib
import time

from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="RADIAL | Chest X-Ray Image Retrieval",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PROJECT CONFIGURATION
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

IMG_SIZE = (224, 224)


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* =====================================================
   GLOBAL
===================================================== */

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --background: #EDF3FF;
    --sidebar: #F8FAFF;
    --white: #FFFFFF;
    --primary: #3478E5;
    --secondary: #5B9AF0;
    --light-blue: #E4EEFF;
    --soft-blue: #DCE9FF;
    --navy: #172B4D;
    --text-secondary: #71809A;
    --border: #E1EAF8;
    --green: #48AA91;
    --green-bg: #E5F5F0;
}

.stApp {
    background: var(--background);
    font-family: 'DM Sans', sans-serif;
    color: var(--navy);
}

[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu,
footer {
    visibility: hidden;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.7rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

p, label, span, div {
    font-family: 'DM Sans', sans-serif;
}

/* =====================================================
   SIDEBAR
===================================================== */

section[data-testid="stSidebar"] {
    background: var(--sidebar);
    border-right: 1px solid #DDE7F7;
    min-width: 215px !important;
    max-width: 215px !important;
}

section[data-testid="stSidebar"] > div {
    padding: 1.3rem 1rem 1rem;
}

.sidebar-brand {
    text-align: center;
    padding: 7px 0 24px;
}

.brand-icon {
    width: 55px;
    height: 55px;
    background: #E2EDFF;
    border: 1px solid #D4E4FF;
    border-radius: 17px;
    margin: 0 auto 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 30px;
}

.brand-name {
    color: #1C3D70;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: 1.3px;
}

.brand-subtitle {
    color: #8291A9;
    font-size: 9px;
    letter-spacing: .5px;
    margin-top: 3px;
}

.sidebar-label {
    color: #95A3B8;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1.4px;
    margin: 22px 0 10px;
}

.sidebar-menu-active {
    background: #E4EEFF;
    color: #3478E5;
    border-radius: 9px;
    padding: 11px 12px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 5px;
}

.sidebar-menu {
    color: #63748F;
    border-radius: 9px;
    padding: 11px 12px;
    font-size: 12px;
    margin-bottom: 5px;
}

.sidebar-stat {
    background: linear-gradient(135deg, #E8F1FF, #F2F7FF);
    border: 1px solid #D9E7FB;
    border-radius: 13px;
    padding: 13px;
    margin-top: 13px;
}

.sidebar-stat-label {
    color: #7184A2;
    font-size: 10px;
}

.sidebar-stat-number {
    color: #1D3E70;
    font-size: 23px;
    font-weight: 800;
    margin-top: 3px;
}

.sidebar-stat-caption {
    color: #8293AC;
    font-size: 9px;
    margin-top: 2px;
}

.sidebar-footer {
    border-top: 1px solid #E1EAF8;
    padding-top: 13px;
    margin-top: 45px;
    color: #91A0B6;
    font-size: 9px;
    line-height: 1.8;
    text-align: center;
}

/* Sidebar widgets */

section[data-testid="stSidebar"] .stSelectbox label {
    color: #526782 !important;
    font-size: 10px !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: #FFFFFF;
    border: 1px solid #DCE6F4;
    border-radius: 8px;
    min-height: 37px;
}

/* =====================================================
   HERO
===================================================== */

.hero {
    min-height: 215px;
    background: linear-gradient(
        110deg,
        #E8F1FF 0%,
        #DFEBFF 58%,
        #D4E5FF 100%
    );
    border: 1px solid #D7E5FA;
    border-radius: 19px;
    padding: 25px 27px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 5px 18px rgba(64, 111, 180, .055);
}

.hero-eyebrow {
    display: inline-block;
    color: #3478E5;
    background: #FFFFFF;
    border: 1px solid #D7E6FF;
    border-radius: 30px;
    padding: 6px 11px;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: .8px;
}

.hero-heading {
    color: #172B4D;
    font-size: clamp(28px, 3vw, 40px);
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -1.3px;
    margin-top: 14px;
}

.hero-heading span {
    color: #3478E5;
}

.hero-description {
    color: #687E9F;
    font-size: 11px;
    line-height: 1.7;
    max-width: 390px;
    margin-top: 11px;
}

.online-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #FFFFFF;
    border: 1px solid #D7EADF;
    color: #388B72;
    border-radius: 20px;
    padding: 6px 10px;
    font-size: 9px;
    font-weight: 700;
}

.online-dot {
    width: 6px;
    height: 6px;
    background: #48AA91;
    border-radius: 50%;
    display: inline-block;
}

/* =====================================================
   SECTION HEADINGS
===================================================== */

.section-heading {
    color: #203858;
    font-size: 16px;
    font-weight: 800;
    letter-spacing: -.3px;
}

.section-subheading {
    color: #8493AA;
    font-size: 10px;
    margin-top: 4px;
    line-height: 1.5;
}

.step-circle {
    width: 29px;
    height: 29px;
    min-width: 29px;
    border-radius: 50%;
    background: #3478E5;
    color: white;
    font-size: 12px;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
}

/* =====================================================
   STATISTIC CARDS
===================================================== */

.stat-card {
    height: 90px;
    background: #FFFFFF;
    border: 1px solid #E1EAF8;
    border-radius: 14px;
    padding: 14px 15px;
    display: flex;
    align-items: center;
    gap: 12px;
    box-shadow: 0 4px 14px rgba(56, 94, 150, .045);
}

.stat-icon {
    width: 42px;
    height: 42px;
    min-width: 42px;
    border-radius: 12px;
    background: #EAF2FF;
    color: #3478E5;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
}

.stat-number {
    color: #1B355B;
    font-size: 24px;
    font-weight: 800;
    line-height: 1.2;
}

.stat-label {
    color: #8290A6;
    font-size: 10px;
    margin-top: 3px;
}

.stat-chart {
    margin-left: auto;
    width: 52px;
    height: 35px;
    opacity: .85;
}

/* =====================================================
   WHITE CONTENT CARDS
===================================================== */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E1EAF8;
    border-radius: 16px;
    box-shadow: 0 4px 16px rgba(56, 94, 150, .045);
}

/* =====================================================
   UPLOAD
===================================================== */

[data-testid="stFileUploader"] {
    background: #F6F9FF;
    border: 1px dashed #8DB6F1;
    border-radius: 12px;
    padding: 10px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
    border: none;
}

[data-testid="stFileUploader"] label {
    color: #617797 !important;
    font-size: 10px !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #647B9B;
}

[data-testid="stFileUploader"] button {
    background: #E4EEFF !important;
    color: #3478E5 !important;
    border: 1px solid #C9DCFA !important;
    border-radius: 8px !important;
    font-size: 10px !important;
    font-weight: 700 !important;
}

/* =====================================================
   PREVIEW
===================================================== */

.preview-empty {
    height: 155px;
    background: #F6F9FF;
    border: 1px dashed #D3E2F6;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 9px;
    color: #91A2BB;
    font-size: 11px;
}

.preview-icon {
    font-size: 32px;
    color: #6B9DE9;
}

.file-info {
    background: #E5F5F0;
    border: 1px solid #D2EDE4;
    border-radius: 11px;
    padding: 12px;
    color: #398D76;
    font-size: 10px;
    line-height: 1.7;
    overflow-wrap: anywhere;
}

.file-info-title {
    font-size: 13px;
    font-weight: 800;
    margin-bottom: 4px;
}

/* =====================================================
   ACTION BAR
===================================================== */

.action-bar {
    background: linear-gradient(105deg, #E3EDFF, #EDF4FF);
    border: 1px solid #D6E5FA;
    border-radius: 14px;
    padding: 14px 16px;
}

.action-info {
    color: #6D82A1;
    font-size: 9px;
    line-height: 1.8;
}

.action-info strong {
    color: #34577F;
    font-weight: 700;
}

/* =====================================================
   BUTTONS
===================================================== */

.stButton > button {
    background: #3478E5;
    color: #FFFFFF !important;
    border: 1px solid #3478E5;
    border-radius: 30px;
    min-height: 43px;
    font-size: 11px;
    font-weight: 700;
    box-shadow: 0 4px 11px rgba(52, 120, 229, .16);
    transition: .2s ease;
}

.stButton > button:hover {
    background: #2569D5;
    border-color: #2569D5;
    color: #FFFFFF !important;
}

.stButton > button:disabled {
    background: #B9CDEB;
    color: #FFFFFF !important;
    border-color: #B9CDEB;
    box-shadow: none;
}

.stDownloadButton > button {
    background: #FFFFFF;
    color: #3478E5 !important;
    border: 1px solid #BBD2F5;
    border-radius: 9px;
    font-size: 10px;
    font-weight: 700;
    min-height: 37px;
}

/* =====================================================
   RESULT GALLERY
===================================================== */

.result-rank {
    display: inline-block;
    background: #3478E5;
    color: #FFFFFF;
    border-radius: 6px;
    padding: 4px 7px;
    font-size: 9px;
    font-weight: 800;
}

.result-filename {
    color: #687D9A;
    font-size: 9px;
    line-height: 1.4;
    overflow-wrap: anywhere;
    min-height: 25px;
    margin-top: 6px;
}

.normal-badge {
    display: inline-block;
    background: #DDF3EB;
    color: #26866C;
    border-radius: 20px;
    padding: 4px 8px;
    font-size: 8px;
    font-weight: 800;
    margin-top: 5px;
}

.pneumonia-badge {
    display: inline-block;
    background: #FCE8E4;
    color: #C46A5B;
    border-radius: 20px;
    padding: 4px 8px;
    font-size: 8px;
    font-weight: 800;
    margin-top: 5px;
}

.similarity-number {
    color: #1D3A65;
    font-size: 12px;
    font-weight: 800;
    margin-top: 7px;
}

div[data-testid="stProgressBar"] > div {
    background: #E5EDFA;
    border-radius: 20px;
}

div[data-testid="stProgressBar"] > div > div {
    background: #4A8BE9;
    border-radius: 20px;
}

/* =====================================================
   TABLE
===================================================== */

div[data-testid="stDataFrame"] {
    border: 1px solid #E1EAF8;
    border-radius: 9px;
    overflow: hidden;
}

div[data-testid="stDataFrame"] * {
    font-size: 10px !important;
}

/* =====================================================
   DISCLAIMER
===================================================== */

.disclaimer {
    background: #E6F0FF;
    border: 1px solid #D5E4FA;
    border-radius: 12px;
    padding: 14px 16px;
    display: flex;
    gap: 11px;
    align-items: flex-start;
}

.disclaimer-icon {
    color: #3478E5;
    font-size: 20px;
}

.disclaimer-title {
    color: #315783;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 3px;
}

.disclaimer-text {
    color: #7185A2;
    font-size: 9px;
    line-height: 1.7;
}

/* =====================================================
   FOOTER
===================================================== */

.footer {
    border-top: 1px solid #DCE6F5;
    padding-top: 13px;
    margin-top: 20px;
    text-align: right;
    color: #8A9AB2;
    font-size: 9px;
}

/* =====================================================
   RESPONSIVE
===================================================== */

@media (max-width: 900px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 20px;
    }

    .hero-heading {
        font-size: 29px;
    }
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. MODEL AND DATA LOADING
# =========================================================

@st.cache_resource(show_spinner=False)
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


@st.cache_data(show_spinner=False)
def load_embeddings(model_name):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=EMBEDDING_FILES[model_name],
        repo_type="dataset"
    )

    data = np.load(path)

    return np.asarray(
        data["gallery"],
        dtype=np.float32
    )


@st.cache_data(show_spinner=False)
def load_gallery_index():

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=GALLERY_INDEX_FILE,
        repo_type="dataset"
    )

    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_gallery_image(label, filename):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"gallery/{label}/{filename}",
        repo_type="dataset"
    )

    return Image.open(path).convert("RGB")


@st.cache_data(show_spinner=False)
def load_hero_image():

    index = load_gallery_index()

    normal_images = index[
        index["label"].astype(str).str.upper() == "NORMAL"
    ]

    if normal_images.empty:
        return None

    relative_path = str(
        normal_images.iloc[0]["relative_path"]
    ).replace("\\", "/")

    filename = relative_path.split("/")[-1]

    return load_gallery_image(
        "NORMAL",
        filename
    )


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    if model_name == "MobileNetV2":

        image_array = (
            tf.keras.applications.mobilenet_v2.preprocess_input(
                image_array
            )
        )

    elif model_name == "DenseNet121":

        image_array = (
            tf.keras.applications.densenet.preprocess_input(
                image_array
            )
        )

    # CNN already has a Rescaling layer.
    # Do not apply external rescaling.

    return image_array


# =========================================================
# 6. FEATURE EXTRACTION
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

    return np.asarray(
        feature,
        dtype=np.float32
    ).reshape(1, -1)


# =========================================================
# 7. IMAGE RETRIEVAL
# =========================================================

def perform_retrieval(
    uploaded_image,
    model_name,
    top_k
):

    model = load_model(model_name)

    gallery_embeddings = load_embeddings(
        model_name
    )

    gallery_index = load_gallery_index()

    if len(gallery_embeddings) != len(gallery_index):
        raise ValueError(
            "Gallery embeddings and gallery index have different lengths."
        )

    query_feature = extract_feature(
        uploaded_image,
        model,
        model_name
    )

    similarities = cosine_similarity(
        query_feature,
        gallery_embeddings
    )[0]

    top_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    results = []

    for rank, index in enumerate(
        top_indices,
        start=1
    ):

        row = gallery_index.iloc[index]

        relative_path = str(
            row["relative_path"]
        ).replace("\\", "/")

        filename = relative_path.split("/")[-1]

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": str(row["label"]).upper(),
            "Similarity": float(similarities[index])
        })

    return results


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div class="brand-icon">🫁</div>
        <div class="brand-name">RADIAL</div>
        <div class="brand-subtitle">MEDICAL IMAGING SYSTEM</div>
    </div>

    <div class="sidebar-label">MAIN MENU</div>

    <div class="sidebar-menu-active">
        ◈ &nbsp; Dashboard
    </div>

    <div class="sidebar-menu">
        ⌕ &nbsp; Image Retrieval
    </div>

    <div class="sidebar-menu">
        ⚙ &nbsp; Settings
    </div>

    <div class="sidebar-label">RETRIEVAL SETTINGS</div>
    """, unsafe_allow_html=True)

    selected_model = st.selectbox(
        "Feature Extractor",
        ["CNN", "MobileNetV2", "DenseNet121"],
        index=0
    )

    top_k = st.selectbox(
        "Top-K Results",
        [5, 10],
        index=0
    )

    st.markdown("""
    <div class="sidebar-stat">
        <div class="sidebar-stat-label">
            GALLERY DATABASE
        </div>

        <div class="sidebar-stat-number">
            5,217
        </div>

        <div class="sidebar-stat-caption">
            Total indexed X-ray images
        </div>

        <svg viewBox="0 0 180 35"
             width="100%"
             height="30"
             preserveAspectRatio="none">
            <path d="M0 28 L22 22 L43 25 L65 11 L88 17 L111 6 L134 13 L157 3 L180 8"
                  fill="none"
                  stroke="#5B9AF0"
                  stroke-width="2.5"
                  stroke-linecap="round"/>
            <path d="M0 28 L22 22 L43 25 L65 11 L88 17 L111 6 L134 13 L157 3 L180 8 L180 35 L0 35 Z"
                  fill="#BBD5FF"
                  opacity=".3"/>
        </svg>
    </div>

    <div class="sidebar-footer">
        〰 &nbsp; 〰 &nbsp; 〰 &nbsp; 〰<br>
        <b style="color:#5279B1;">RADIAL v1.0</b><br>
        UMM · 2026
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. HERO SECTION
# =========================================================

hero_left, hero_right = st.columns(
    [1.25, 0.9],
    gap="medium",
    vertical_alignment="center"
)

with hero_left:

    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">
            AI-POWERED DIAGNOSTIC TOOL
        </div>

        <div class="hero-heading">
            Chest X-Ray<br>
            <span>Image Retrieval</span>
        </div>

        <div class="hero-description">
            Find visually similar chest X-ray images
            using deep learning feature extraction.
        </div>
    </div>
    """, unsafe_allow_html=True)

with hero_right:

    with st.container(border=True):

        status_col, status_space = st.columns(
            [1, 1.1],
            vertical_alignment="center"
        )

        with status_col:
            st.markdown("""
            <div class="online-badge">
                <span class="online-dot"></span>
                System Online
            </div>
            """, unsafe_allow_html=True)

        try:

            hero_image = load_hero_image()

            if hero_image is not None:
                st.image(
                    hero_image,
                    use_container_width=True
                )
            else:
                st.markdown(
                    "<div class='preview-empty'>🩻</div>",
                    unsafe_allow_html=True
                )

        except Exception:
            st.markdown("""
            <div class="preview-empty">
                <div class="preview-icon">🩻</div>
                Medical X-Ray Imaging
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 10. STATISTICS
# =========================================================

st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)

def stat_chart():
    return """
    <svg class="stat-chart" viewBox="0 0 60 40">
        <path d="M2 32 L13 26 L24 29 L36 13 L47 18 L58 5"
              fill="none"
              stroke="#5B9AF0"
              stroke-width="2.5"
              stroke-linecap="round"/>
        <path d="M2 32 L13 26 L24 29 L36 13 L47 18 L58 5"
              fill="none"
              stroke="#B8D4FF"
              stroke-width="7"
              opacity=".15"/>
    </svg>
    """


stat1, stat2, stat3 = st.columns(
    3,
    gap="medium"
)

with stat1:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">▤</div>
        <div>
            <div class="stat-number">5,217</div>
            <div class="stat-label">Gallery Images</div>
        </div>
        {stat_chart()}
    </div>
    """, unsafe_allow_html=True)

with stat2:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">✧</div>
        <div>
            <div class="stat-number">03</div>
            <div class="stat-label">Models</div>
        </div>
        {stat_chart()}
    </div>
    """, unsafe_allow_html=True)

with stat3:
    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-icon">▦</div>
        <div>
            <div class="stat-number">02</div>
            <div class="stat-label">Categories</div>
        </div>
        {stat_chart()}
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 11. UPLOAD AND PREVIEW
# =========================================================

st.markdown("<div style='height:19px'></div>", unsafe_allow_html=True)

upload_col, preview_col = st.columns(
    [1, 1],
    gap="medium"
)

with upload_col:

    with st.container(border=True):

        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;">
            <div class="step-circle">1</div>
            <div>
                <div class="section-heading">
                    Upload X-Ray Image
                </div>
                <div class="section-subheading">
                    Select an image from your device.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Drag & drop or choose an image file (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Upload a chest X-ray image."
        )

        st.markdown("""
        <div style="
            color:#96A5BA;
            font-size:9px;
            margin-top:3px;
        ">
            Supported formats: JPG · JPEG · PNG
        </div>
        """, unsafe_allow_html=True)


with preview_col:

    with st.container(border=True):

        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;">
            <div class="step-circle">2</div>
            <div>
                <div class="section-heading">
                    Image Preview
                </div>
                <div class="section-subheading">
                    Review your selected X-ray image.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)

        if uploaded_file is not None:

            preview_image = Image.open(
                uploaded_file
            ).convert("RGB")

            image_width, image_height = preview_image.size

            image_col, info_col = st.columns(
                [1.1, 0.9],
                gap="small",
                vertical_alignment="center"
            )

            with image_col:
                st.image(
                    preview_image,
                    use_container_width=True
                )

            with info_col:
                st.markdown(f"""
                <div class="file-info">
                    <div class="file-info-title">
                        ✓ Image Loaded!
                    </div>
                    <b>Filename</b><br>
                    {uploaded_file.name}<br><br>
                    <b>Dimensions</b><br>
                    {image_width} × {image_height} px<br><br>
                    <b>Format</b><br>
                    {preview_image.format or uploaded_file.type}
                </div>
                """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="preview-empty">
                <div class="preview-icon">🩻</div>
                <div>No image selected</div>
                <div style="font-size:9px;">
                    Upload an X-ray image to preview it here.
                </div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 12. RETRIEVAL ACTION BAR
# =========================================================

st.markdown("<div style='height:15px'></div>", unsafe_allow_html=True)

with st.container(border=True):

    action_left, action_button, action_right = st.columns(
        [1.2, 1.1, 1.2],
        gap="medium",
        vertical_alignment="center"
    )

    with action_left:

        st.markdown("""
        <div style="display:flex;align-items:center;gap:10px;">
            <div class="step-circle">3</div>
            <div>
                <div class="section-heading" style="font-size:13px;">
                    Find Similar Images
                </div>
                <div class="section-subheading">
                    Start the retrieval process.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with action_button:

        search_button = st.button(
            "⌕  Search Similar Images  →",
            use_container_width=True,
            disabled=uploaded_file is None
        )

    with action_right:

        st.markdown(f"""
        <div class="action-info">
            <strong>ⓘ Retrieval Configuration</strong><br>
            Model: <strong>{selected_model}</strong><br>
            Top-K: <strong>{top_k}</strong><br>
            Similarity: <strong>Cosine Similarity</strong>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 13. EXECUTE RETRIEVAL
# =========================================================

if search_button and uploaded_file is not None:

    uploaded_bytes = uploaded_file.getvalue()

    file_hash = hashlib.md5(
        uploaded_bytes
    ).hexdigest()

    signature = (
        file_hash,
        selected_model,
        top_k
    )

    st.session_state["retrieval_signature"] = signature
    st.session_state.pop("retrieval_results", None)

    try:

        query_image = Image.open(
            uploaded_file
        ).convert("RGB")

        with st.spinner(
            f"Retrieving similar images using {selected_model}..."
        ):

            start_time = time.time()

            results = perform_retrieval(
                query_image,
                selected_model,
                top_k
            )

            elapsed_time = time.time() - start_time

        st.session_state["retrieval_results"] = results
        st.session_state["retrieval_time"] = elapsed_time

        st.success("Image retrieval completed successfully.")

    except Exception as error:

        st.session_state.pop(
            "retrieval_results",
            None
        )

        st.error("The retrieval process could not be completed.")
        st.exception(error)


# =========================================================
# 14. RETRIEVAL RESULTS
# =========================================================

if uploaded_file is not None:

    current_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    current_signature = (
        current_hash,
        selected_model,
        top_k
    )

    saved_signature = st.session_state.get(
        "retrieval_signature"
    )

    retrieval_results = st.session_state.get(
        "retrieval_results"
    )

    if (
        retrieval_results is not None
        and saved_signature == current_signature
    ):

        st.markdown(
            "<div style='height:20px'></div>",
            unsafe_allow_html=True
        )

        with st.container(border=True):

            gallery_col, details_col = st.columns(
                [2.4, 1],
                gap="large"
            )

            # -----------------------------------------
            # LEFT: RETRIEVAL GALLERY
            # -----------------------------------------

            with gallery_col:

                st.markdown("""
                <div class="section-heading">
                    ▤ &nbsp; Retrieval Results
                </div>

                <div class="section-subheading">
                    Images are ranked by highest similarity score.
                </div>
                """, unsafe_allow_html=True)

                st.markdown(
                    "<div style='height:15px'></div>",
                    unsafe_allow_html=True
                )

                # Always five columns per row.
                for start in range(
                    0,
                    len(retrieval_results),
                    5
                ):

                    batch = retrieval_results[
                        start:start + 5
                    ]

                    columns = st.columns(
                        5,
                        gap="small"
                    )

                    for col, result in zip(
                        columns,
                        batch
                    ):

                        with col:

                            try:

                                gallery_image = load_gallery_image(
                                    result["Label"],
                                    result["Filename"]
                                )

                                st.image(
                                    gallery_image,
                                    use_container_width=True
                                )

                                if result["Label"] == "NORMAL":
                                    badge_class = "normal-badge"
                                else:
                                    badge_class = "pneumonia-badge"

                                st.markdown(f"""
                                <div class="result-rank">
                                    #{result['Rank']}
                                </div>

                                <div class="result-filename">
                                    {result['Filename']}
                                </div>

                                <div class="{badge_class}">
                                    {result['Label']}
                                </div>

                                <div class="similarity-number">
                                    {result['Similarity'] * 100:.2f}%
                                </div>
                                """, unsafe_allow_html=True)

                                st.progress(
                                    float(
                                        np.clip(
                                            result["Similarity"],
                                            0,
                                            1
                                        )
                                    )
                                )

                            except Exception as error:

                                st.warning(
                                    f"Could not load image: {result['Filename']}"
                                )

            # -----------------------------------------
            # RIGHT: RESULT DETAILS
            # -----------------------------------------

            with details_col:

                st.markdown("""
                <div class="section-heading">
                    Result Details
                </div>

                <div class="section-subheading">
                    Summary of retrieved images.
                </div>
                """, unsafe_allow_html=True)

                st.markdown(
                    "<div style='height:13px'></div>",
                    unsafe_allow_html=True
                )

                results_df = pd.DataFrame(
                    retrieval_results
                )

                display_df = results_df.copy()

                display_df["Similarity (%)"] = (
                    display_df["Similarity"] * 100
                ).round(2)

                display_df = display_df[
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
                    height=320
                )

                csv_data = display_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "↓  Download CSV",
                    data=csv_data,
                    file_name="radial_retrieval_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.markdown(
                    "<div style='height:12px'></div>",
                    unsafe_allow_html=True
                )

                st.markdown(f"""
                <div class="section-subheading"
                     style="line-height:2;">
                    <b>Feature Extractor:</b> {selected_model}<br>
                    <b>Retrieved Images:</b> {len(retrieval_results)}<br>
                    <b>Processing Time:</b>
                    {st.session_state.get("retrieval_time", 0):.2f} seconds
                </div>
                """, unsafe_allow_html=True)


# =========================================================
# 15. DISCLAIMER
# =========================================================

st.markdown(
    "<div style='height:16px'></div>",
    unsafe_allow_html=True
)

st.markdown("""
<div class="disclaimer">
    <div class="disclaimer-icon">🛡</div>

    <div>
        <div class="disclaimer-title">
            Research Disclaimer
        </div>

        <div class="disclaimer-text">
            Similarity scores represent visual feature similarity
            between images and do not indicate diagnostic certainty
            or clinical confidence. RADIAL is intended for research
            and image retrieval purposes and is not a replacement
            for professional medical interpretation.
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 16. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    RADIAL &nbsp; • &nbsp;
    Chest X-Ray Image Retrieval System
</div>
""", unsafe_allow_html=True)
