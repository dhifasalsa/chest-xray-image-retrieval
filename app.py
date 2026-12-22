
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib
import time

from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RADIAL | AI Chest X-Ray Retrieval",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
GALLERY_COUNT = 5217


# =====================================================
# 2. MODERN MEDICAL DASHBOARD CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #101D32;
    --navy-light: #172A43;
    --cyan: #36C6D3;
    --ice: #DDF5FA;
    --background: #F3F7FB;
    --white: #FFFFFF;
    --text: #18344B;
    --muted: #8295A8;
    --border: #E3EBF3;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* SIDEBAR */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101D32 0%, #142B43 100%);
    border-right: 1px solid #263F59;
}

section[data-testid="stSidebar"] * {
    color: #E9F4FC;
}

section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {
    background: #203B55;
    border: 1px solid #36556D;
    border-radius: 10px;
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #A8BED0;
}

.sidebar-brand {
    text-align: center;
    padding: 18px 5px 22px;
}

.sidebar-logo {
    width: 75px;
    height: 75px;
    margin: auto;
    border-radius: 22px;
    background: linear-gradient(135deg, #36C6D3, #A2E9EE);
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 39px;
    box-shadow: 0 8px 30px rgba(54,198,211,.25);
}

.sidebar-brand h1 {
    color: white;
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 4px;
    margin: 13px 0 0;
}

.sidebar-brand p {
    color: #8CAEC2;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 3px;
}

.sidebar-label {
    color: #7F9DB4;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin: 20px 0 10px;
}

.sidebar-info {
    background: linear-gradient(135deg, #1E4059, #19354E);
    border: 1px solid #365D73;
    border-radius: 15px;
    padding: 17px;
    margin-top: 15px;
}

.sidebar-info .small {
    color: #A5C1D0;
    font-size: 10px;
    letter-spacing: 1px;
}

.sidebar-info .big {
    color: #55D9E1;
    font-size: 29px;
    font-weight: 800;
    margin: 4px 0;
}

.sidebar-info .category {
    color: #D6E9F3;
    font-size: 12px;
}

/* HERO SECTION */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #101D32 0%, #183B55 65%, #146477 100%);
    border-radius: 23px;
    padding: 35px 38px;
    margin-bottom: 25px;
    border: 1px solid #244C66;
    box-shadow: 0 10px 35px rgba(16,29,50,.12);
}

.hero::after {
    content: "🩻";
    position: absolute;
    right: 7%;
    top: 12%;
    font-size: 115px;
    opacity: .12;
}

.hero-tag {
    display: inline-block;
    background: rgba(54,198,211,.15);
    color: #72E3EA;
    border: 1px solid rgba(114,227,234,.25);
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.4px;
}

.hero h1 {
    color: #FFFFFF;
    font-family: 'Manrope', sans-serif;
    font-size: 39px;
    line-height: 1.18;
    font-weight: 800;
    margin: 17px 0 10px;
}

.hero p {
    color: #B7CDDC;
    font-size: 14px;
    line-height: 1.8;
    max-width: 620px;
}

.hero-status {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    margin-top: 15px;
    background: rgba(255,255,255,.08);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 30px;
    padding: 8px 13px;
    color: #BCEEF0;
    font-size: 11px;
}

/* METRIC CARDS */

.metric-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 19px 20px;
    min-height: 125px;
    box-shadow: 0 4px 16px rgba(24,52,75,.035);
    transition: .2s ease;
}

.metric-card:hover {
    border-color: #A9DDE3;
    transform: translateY(-3px);
    box-shadow: 0 8px 22px rgba(24,52,75,.07);
}

.metric-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.metric-icon {
    background: #E5F7F8;
    width: 39px;
    height: 39px;
    border-radius: 11px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 19px;
}

.metric-label {
    color: #8295A8;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
}

.metric-value {
    color: #18344B;
    font-family: 'Manrope', sans-serif;
    font-size: 29px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-note {
    color: #93A2B1;
    font-size: 10px;
    margin-top: 2px;
}

/* SECTION HEADINGS */

.section-heading {
    color: #18344B;
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 800;
    margin-top: 29px;
    margin-bottom: 4px;
}

.section-description {
    color: #8798A8;
    font-size: 12px;
    margin-bottom: 17px;
}

.step-number {
    display: inline-flex;
    background: #DDF5FA;
    color: #147D91;
    width: 31px;
    height: 31px;
    align-items: center;
    justify-content: center;
    border-radius: 10px;
    font-weight: 800;
    margin-right: 9px;
}

.step-heading {
    color: #18344B;
    font-size: 16px;
    font-weight: 800;
}

/* UPLOAD */

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1.5px dashed #9BCBD5;
    border-radius: 17px;
    padding: 17px;
}

[data-testid="stFileUploader"] section {
    background: #F6FBFD;
    border-radius: 12px;
}

[data-testid="stFileUploader"] button {
    background: #183B55;
    color: white;
    border: none;
    border-radius: 8px;
}

/* BUTTON */

.stButton > button {
    background: linear-gradient(100deg, #167E94, #25B5C5);
    color: #FFFFFF;
    border: none;
    border-radius: 11px;
    min-height: 47px;
    font-weight: 800;
    transition: .2s ease;
    box-shadow: 0 5px 14px rgba(22,126,148,.16);
}

.stButton > button:hover {
    background: linear-gradient(100deg, #12677B, #1596A8);
    color: white;
    border: none;
    transform: translateY(-2px);
}

.stButton > button:disabled {
    background: #AFC5CD;
    color: white;
}

/* PREVIEW */

.preview-empty {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 16px;
    min-height: 265px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
}

.preview-empty .icon {
    font-size: 45px;
    margin-bottom: 10px;
}

.preview-empty b {
    color: #18344B;
    font-size: 14px;
}

.preview-empty p {
    color: #93A2B1;
    font-size: 11px;
}

/* CONFIGURATION */

.config-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 15px 18px;
    min-height: 83px;
}

.config-label {
    color: #8A9AAA;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
}

.config-value {
    color: #18344B;
    font-size: 13px;
    font-weight: 800;
    margin-top: 7px;
}

/* RESULT CARDS */

.result-card {
    background: #FFFFFF;
    border: 1px solid #E3EBF3;
    border-radius: 15px;
    padding: 11px;
    margin-bottom: 8px;
    box-shadow: 0 4px 15px rgba(24,52,75,.04);
}

.rank-tag {
    display: inline-block;
    background: #183B55;
    color: white;
    padding: 5px 10px;
    border-radius: 7px;
    font-size: 10px;
    font-weight: 800;
    margin-bottom: 10px;
}

.label-normal {
    display: inline-block;
    background: #E0F5EB;
    color: #26815A;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 800;
}

.label-pneumonia {
    display: inline-block;
    background: #FFF0E8;
    color: #C06A42;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 800;
}

.score-label {
    color: #8295A8;
    font-size: 10px;
    margin-top: 12px;
}

.score-value {
    color: #16899B;
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
}

.result-summary {
    background: linear-gradient(110deg, #E5F7FA, #F4FBFD);
    border: 1px solid #CDEBF0;
    border-radius: 15px;
    padding: 15px 19px;
    margin: 15px 0 20px;
}

.result-summary b {
    color: #176D80;
    font-size: 13px;
}

.result-summary p {
    color: #6D8D9A;
    font-size: 11px;
    margin: 4px 0 0;
}

/* TABLE */

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* PROGRESS */

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #16899B, #45CCD2);
}

/* DISCLAIMER */

.disclaimer {
    background: #FFF9EE;
    border: 1px solid #F0DFC0;
    border-left: 4px solid #D6A85D;
    border-radius: 12px;
    padding: 15px 18px;
    color: #80633E;
    font-size: 11px;
    line-height: 1.8;
    margin-top: 28px;
}

.footer {
    border-top: 1px solid #E1EAF1;
    color: #93A2B1;
    text-align: center;
    font-size: 10px;
    padding: 22px 0 8px;
    margin-top: 22px;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

@media (max-width: 768px) {
    .hero {
        padding: 25px 20px;
    }

    .hero h1 {
        font-size: 29px;
    }

    .hero::after {
        font-size: 70px;
        right: 4%;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL AND DATA
# =====================================================

@st.cache_resource(show_spinner="Loading feature extraction model...")
def load_model(model_name):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        filename=MODEL_FILES[model_name]
    )

    return tf.keras.models.load_model(
        path,
        compile=False
    )


@st.cache_data(show_spinner="Loading image embeddings...")
def load_embeddings(model_name):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        filename=EMBEDDING_FILES[model_name]
    )

    data = np.load(path)

    return np.asarray(
        data["gallery"],
        dtype=np.float32
    )


@st.cache_data(show_spinner="Loading gallery index...")
def load_gallery_index():

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        filename=GALLERY_INDEX_FILE
    )

    return pd.read_csv(path)


@st.cache_data(show_spinner="Loading gallery image...")
def load_gallery_image(label, filename):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        filename=f"gallery/{label}/{filename}"
    )

    return Image.open(path).convert("RGB")


# =====================================================
# 4. IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB").resize(IMG_SIZE)

    array = np.asarray(
        image,
        dtype=np.float32
    )

    array = np.expand_dims(array, axis=0)

    if model_name == "MobileNetV2":

        array = tf.keras.applications.mobilenet_v2.preprocess_input(
            array
        )

    elif model_name == "DenseNet121":

        array = tf.keras.applications.densenet.preprocess_input(
            array
        )

    # CNN already contains Rescaling internally.
    return array


def extract_feature(image, model, model_name):

    array = preprocess_image(
        image,
        model_name
    )

    feature = model.predict(
        array,
        verbose=0
    )

    return np.asarray(
        feature,
        dtype=np.float32
    ).reshape(1, -1)


# =====================================================
# 5. IMAGE RETRIEVAL
# =====================================================

def perform_retrieval(image, model_name, top_k):

    model = load_model(model_name)

    gallery_embeddings = load_embeddings(model_name)

    gallery_index = load_gallery_index()

    if len(gallery_embeddings) != len(gallery_index):

        raise ValueError(
            "Jumlah embedding tidak sama dengan gallery index."
        )

    query_feature = extract_feature(
        image,
        model,
        model_name
    )

    scores = cosine_similarity(
        query_feature,
        gallery_embeddings
    )[0]

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for rank, idx in enumerate(indices, start=1):

        row = gallery_index.iloc[idx]

        filename = str(
            row["relative_path"]
        ).split("/")[-1]

        label = str(
            row["label"]
        ).upper()

        results.append({
            "rank": rank,
            "filename": filename,
            "label": label,
            "similarity": float(scores[idx])
        })

    return results


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-logo">🩻</div>
        <h1>RADIAL</h1>
        <p>AI MEDICAL IMAGING</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-label">MAIN NAVIGATION</div>',
        unsafe_allow_html=True
    )

    st.markdown("🏠  **Dashboard Overview**")
    st.markdown("🔬  **Image Retrieval**")
    st.markdown("📊  **Analysis Results**")

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-label">RETRIEVAL CONFIGURATION</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Configure the feature extraction model and retrieval quantity."
    )

    model_name = st.selectbox(
        "Feature Extraction Model",
        ["CNN", "MobileNetV2", "DenseNet121"]
    )

    top_k = st.selectbox(
        "Number of Retrieved Images",
        [5, 10]
    )

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-label">DATABASE INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-info">
        <div class="small">TOTAL GALLERY IMAGES</div>
        <div class="big">5,217</div>
        <hr style="border-color:#365D73;">
        <div class="small">AVAILABLE CATEGORIES</div>
        <div class="category">Normal &nbsp; • &nbsp; Pneumonia</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.caption("RADIAL | Version 2.0")
    st.caption("Academic Research Project")


# =====================================================
# 7. HERO HEADER
# =====================================================

st.markdown("""
<div class="hero">

    <span class="hero-tag">
        ✦ ARTIFICIAL INTELLIGENCE · MEDICAL IMAGING
    </span>

    <h1>
        Chest X-Ray<br>
        Image Retrieval
    </h1>

    <p>
        An intelligent image retrieval platform powered by
        deep learning. Discover visually similar chest X-ray
        images through advanced feature extraction and
        similarity matching.
    </p>

    <div class="hero-status">
        ● &nbsp; SYSTEM READY
        &nbsp;&nbsp; | &nbsp;&nbsp;
        DEEP LEARNING ENABLED
    </div>

</div>
""", unsafe_allow_html=True)


# =====================================================
# 8. DASHBOARD OVERVIEW
# =====================================================

st.markdown(
    '<div class="section-heading">System Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'An overview of the available models and medical image database.'
    '</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

metrics = [
    ("AVAILABLE MODELS", "03", "CNN architectures", "🧠"),
    ("GALLERY IMAGES", "5,217", "Medical image collection", "🩻"),
    ("IMAGE CATEGORIES", "02", "Normal and Pneumonia", "📂"),
    ("SIMILARITY METHOD", "COSINE", "Feature similarity matching", "🔎")
]

for col, metric in zip([c1, c2, c3, c4], metrics):

    label, value, note, icon = metric

    with col:

        st.markdown(f"""
        <div class="metric-card">

            <div class="metric-top">
                <div class="metric-label">{label}</div>
                <div class="metric-icon">{icon}</div>
            </div>

            <div class="metric-value"
                 style="font-size:{'22px' if value == 'COSINE' else '29px'}">
                {value}
            </div>

            <div class="metric-note">{note}</div>

        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 9. IMAGE RETRIEVAL WORKSPACE
# =====================================================

st.markdown(
    '<div class="section-heading">Image Retrieval Workspace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Upload a chest X-ray image to search for visually similar '
    'images in the medical image gallery.'
    '</div>',
    unsafe_allow_html=True
)

upload_col, preview_col = st.columns(
    [1.1, 0.9],
    gap="large"
)


with upload_col:

    st.markdown("""
    <span class="step-number">01</span>
    <span class="step-heading">Upload X-Ray Image</span>
    """, unsafe_allow_html=True)

    st.caption(
        "Select a chest X-ray image from your device."
    )

    uploaded_file = st.file_uploader(
        "Choose a chest X-ray image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    st.caption(
        "Supported formats: JPG, JPEG and PNG."
    )


with preview_col:

    st.markdown("""
    <span class="step-number">02</span>
    <span class="step-heading">Image Preview</span>
    """, unsafe_allow_html=True)

    if uploaded_file is not None:

        query_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            query_image,
            caption=f"Uploaded Image • {uploaded_file.name}",
            use_container_width=True
        )

        st.success(
            "X-Ray image successfully uploaded."
        )

    else:

        st.markdown("""
        <div class="preview-empty">

            <div class="icon">🩻</div>

            <b>Waiting for X-Ray Image</b>

            <p>
                Your uploaded medical image<br>
                will appear here.
            </p>

        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 10. RETRIEVAL CONFIGURATION AND BUTTON
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)

button_col, config_col = st.columns(
    [1, 1.7],
    gap="large"
)

with button_col:

    st.markdown("""
    <span class="step-number">03</span>
    <span class="step-heading">Start Retrieval</span>
    """, unsafe_allow_html=True)

    st.caption(
        "Find the most visually similar images."
    )

    run_retrieval = st.button(
        "🔎  Search Similar Images",
        use_container_width=True,
        disabled=uploaded_file is None
    )


with config_col:

    st.markdown(f"""
    <div class="config-card">

        <div class="config-label">
            CURRENT SEARCH CONFIGURATION
        </div>

        <div class="config-value">
            MODEL: {model_name}
            &nbsp;&nbsp; | &nbsp;&nbsp;
            TOP-K: {top_k} IMAGES
        </div>

        <div style="color:#8295A8;font-size:11px;margin-top:5px;">
            Similarity Algorithm: Cosine Similarity
        </div>

    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 11. EXECUTE IMAGE RETRIEVAL
# =====================================================

if uploaded_file is not None:

    file_signature = hashlib.md5(
        uploaded_file.getvalue()
        + model_name.encode()
        + str(top_k).encode()
    ).hexdigest()

    if run_retrieval:

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            with st.spinner(
                f"Extracting features and searching with {model_name}..."
            ):

                start_time = time.time()

                results = perform_retrieval(
                    image,
                    model_name,
                    top_k
                )

                elapsed = time.time() - start_time

            st.session_state["results"] = results

            st.session_state["signature"] = file_signature

            st.session_state["elapsed"] = elapsed

            st.success(
                "Image retrieval completed successfully!"
            )

        except Exception as error:

            st.error(
                "The retrieval process encountered an error."
            )

            st.exception(error)


# =====================================================
# 12. DISPLAY RETRIEVAL RESULTS
# =====================================================

if (
    uploaded_file is not None
    and st.session_state.get("signature") == file_signature
):

    results = st.session_state["results"]

    st.markdown("---")

    st.markdown("""
    <span class="step-number">04</span>
    <span class="step-heading">Retrieval Results</span>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-description">'
        'The following images are ranked based on their '
        'Cosine Similarity scores.'
        '</div>',
        unsafe_allow_html=True
    )

    # RESULT SUMMARY

    st.markdown("""
    <div class="result-summary">

        <b>✦ Retrieval Completed Successfully</b>

        <p>
            The system has extracted image features and identified
            the most visually similar images from the gallery.
        </p>

    </div>
    """, unsafe_allow_html=True)

    # RESULT METRICS

    r1, r2, r3 = st.columns(3)

    with r1:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">MODEL USED</div>
            <div class="metric-value" style="font-size:21px;">
                {model_name}
            </div>
            <div class="metric-note">Feature extractor</div>
        </div>
        """, unsafe_allow_html=True)

    with r2:

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">RETRIEVED IMAGES</div>
            <div class="metric-value">{len(results)}</div>
            <div class="metric-note">Top-K results</div>
        </div>
        """, unsafe_allow_html=True)

    with r3:

        elapsed = st.session_state.get("elapsed", 0)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">PROCESSING TIME</div>
            <div class="metric-value">{elapsed:.2f}s</div>
            <div class="metric-note">Total retrieval duration</div>
        </div>
        """, unsafe_allow_html=True)


    # RESULT GALLERY

    st.markdown(
        '<div class="section-heading">Similar Image Gallery</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Ranked medical images with their corresponding similarity scores.'
        '</div>',
        unsafe_allow_html=True
    )

    for start in range(0, len(results), 5):

        batch_results = results[start:start + 5]

        result_columns = st.columns(
            len(batch_results),
            gap="medium"
        )

        for col, result in zip(
            result_columns,
            batch_results
        ):

            with col:

                gallery_image = load_gallery_image(
                    result["label"],
                    result["filename"]
                )

                st.markdown(
                    f'<span class="rank-tag">'
                    f'RANK #{result["rank"]:02d}</span>',
                    unsafe_allow_html=True
                )

                st.image(
                    gallery_image,
                    use_container_width=True
                )

                if result["label"] == "NORMAL":

                    st.markdown(
                        '<span class="label-normal">'
                        '● NORMAL</span>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<span class="label-pneumonia">'
                        '● PNEUMONIA</span>',
                        unsafe_allow_html=True
                    )

                score = result["similarity"]

                st.markdown(f"""
                <div class="score-label">
                    SIMILARITY SCORE
                </div>

                <div class="score-value">
                    {score * 100:.2f}%
                </div>
                """, unsafe_allow_html=True)

                st.progress(
                    float(
                        np.clip(score, 0.0, 1.0)
                    )
                )

                st.caption(
                    result["filename"]
                )


    # RESULT TABLE AND DOWNLOAD

    st.markdown("<br>", unsafe_allow_html=True)

    with st.expander(
        "📊  View Detailed Retrieval Information",
        expanded=False
    ):

        result_table = pd.DataFrame([
            {
                "Rank": item["rank"],
                "Image Filename": item["filename"],
                "Category": item["label"],
                "Similarity Score": round(
                    item["similarity"],
                    4
                )
            }
            for item in results
        ])

        st.dataframe(
            result_table,
            use_container_width=True,
            hide_index=True
        )

        csv_data = result_table.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Results (CSV)",
            data=csv_data,
            file_name="chest_xray_retrieval_results.csv",
            mime="text/csv",
            use_container_width=True
        )


# =====================================================
# 13. MEDICAL DISCLAIMER
# =====================================================

st.markdown("""
<div class="disclaimer">

    <b>⚠ MEDICAL RESEARCH DISCLAIMER</b><br>

    This application is developed for academic research and
    medical image retrieval purposes. Similarity scores indicate
    visual feature similarity between images and do not represent
    diagnostic probability or clinical certainty.

    The retrieved image categories are inherited from the
    dataset labels. This system is not intended to replace
    professional medical interpretation or clinical diagnosis.

</div>
""", unsafe_allow_html=True)


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown("""
<div class="footer">

    <b style="color:#53758D;">RADIAL</b>
    &nbsp; | &nbsp;
    AI Chest X-Ray Image Retrieval System

    <br>

    Powered by Deep Learning & Cosine Similarity

    <br>

    Academic Research Project • Version 2.0

</div>
""", unsafe_allow_html=True)
