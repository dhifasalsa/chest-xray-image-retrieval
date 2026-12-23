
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
import streamlit.components.v1 as components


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

GALLERY_TOTAL = 5217
MODEL_TOTAL = 3


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

:root {
    --maroon: #761F36;
    --maroon-dark: #5E162A;
    --maroon-light: #F5E9ED;
    --yellow: #F2C94C;
    --yellow-light: #FFF7DC;
    --page: #F8F6F5;
    --white: #FFFFFF;
    --text: #29252A;
    --muted: #777078;
}

/* GLOBAL */

html, body, [data-testid="stAppViewContainer"] {
    background: var(--page);
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #EEE5E7;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 5px 28px 5px;
}

.logo-icon {
    background: var(--maroon);
    color: white;
    width: 44px;
    height: 44px;
    border-radius: 13px;
    display: flex;
    justify-content: center;
    align-items: center;
    font-size: 23px;
}

.logo-title {
    font-size: 23px;
    font-weight: 850;
    letter-spacing: 1px;
    color: var(--maroon);
}

.logo-subtitle {
    font-size: 10px;
    letter-spacing: 1.5px;
    color: #958A8E;
    margin-top: -3px;
}

.sidebar-section {
    color: #9A8C91;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin: 20px 0 10px 4px;
}

.sidebar-note {
    background: #F9F4F5;
    padding: 13px;
    border-radius: 12px;
    border: 1px solid #F0E4E7;
    color: #66565C;
    font-size: 12px;
    line-height: 1.6;
}

/* INPUTS */

.stSelectbox label,
.stFileUploader label {
    color: #51464A !important;
    font-weight: 650 !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    border-radius: 10px;
    border-color: #E8DDE0;
    background: white;
}

[data-testid="stFileUploader"] {
    background: #FBF9F8;
    border: 1.5px dashed #C9AAB3;
    border-radius: 14px;
    padding: 12px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #FBF9F8;
    border-radius: 10px;
}

/* SECTION */

.section-heading {
    font-size: 19px;
    font-weight: 800;
    color: #35252B;
    margin: 28px 0 5px 0;
}

.section-caption {
    font-size: 12px;
    color: #8A8084;
    margin-bottom: 16px;
}

/* STAT CARDS */

.stat-card {
    background: white;
    border: 1px solid #EEE6E7;
    border-radius: 15px;
    padding: 19px 20px;
    min-height: 110px;
    box-shadow: 0 3px 12px rgba(50,20,30,0.025);
    position: relative;
    overflow: hidden;
}

.stat-card::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 4px;
    height: 100%;
    background: var(--yellow);
}

.stat-label {
    color: #898087;
    font-size: 11px;
    font-weight: 650;
    margin-bottom: 9px;
}

.stat-value {
    color: var(--maroon);
    font-size: 27px;
    font-weight: 850;
}

.stat-description {
    color: #A1989C;
    font-size: 10px;
    margin-top: 3px;
}

/* WORKSPACE PANELS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-color: #EEE6E7 !important;
    border-radius: 15px !important;
}

.panel-heading {
    color: #3A2930;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 5px;
}

.panel-description {
    color: #92878B;
    font-size: 11px;
    margin-bottom: 15px;
}

/* PREVIEW */

.preview-container {
    background: #FBF9F8;
    border: 1px solid #F0E8E9;
    border-radius: 12px;
    padding: 15px;
    text-align: center;
}

/* BUTTONS */

.stButton > button {
    background: var(--maroon);
    color: white;
    border: 1px solid var(--maroon);
    border-radius: 10px;
    font-weight: 750;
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
    background: #D7C8CC;
    color: #FFFFFF;
    border-color: #D7C8CC;
    cursor: not-allowed;
}

.stDownloadButton > button {
    background: var(--yellow-light);
    color: var(--maroon);
    border: 1px solid #EEDB9D;
    border-radius: 9px;
    font-weight: 750;
}

.stDownloadButton > button:hover {
    background: var(--yellow);
    color: var(--maroon-dark);
    border-color: var(--yellow);
}

/* RESULTS */

.result-card {
    background: white;
    border: 1px solid #EEE6E7;
    border-radius: 13px;
    padding: 10px;
    margin-bottom: 10px;
}

.result-rank {
    display: inline-block;
    background: var(--maroon-light);
    color: var(--maroon);
    border-radius: 7px;
    padding: 4px 9px;
    font-size: 10px;
    font-weight: 800;
    margin-bottom: 8px;
}

.result-score {
    color: var(--maroon);
    font-size: 16px;
    font-weight: 850;
    margin-top: 3px;
}

.normal-label {
    color: #23845A;
    background: #E8F5EE;
    border-radius: 6px;
    padding: 4px 7px;
}

.pneumonia-label {
    color: #A85A21;
    background: #FFF0E3;
    border-radius: 6px;
    padding: 4px 7px;
}

/* INFO */

.info-box {
    background: #FFF9E8;
    border: 1px solid #F0DEAA;
    border-left: 4px solid var(--yellow);
    padding: 14px 17px;
    border-radius: 10px;
    color: #695B35;
    font-size: 11px;
    line-height: 1.7;
}

/* TABLE */

[data-testid="stDataFrame"] {
    border: 1px solid #EEE6E7;
    border-radius: 10px;
    overflow: hidden;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #A39A9E;
    font-size: 10px;
    padding: 25px 0 5px 0;
}

hr {
    border-color: #EEE5E7;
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

    # CNN extractor already contains a Rescaling layer.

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
            "Label": str(row["label"]),
            "Similarity": float(similarity_scores[index])
        })

    return results


# =========================================================
# 11. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-logo">
        <div class="logo-icon">🩻</div>
        <div>
            <div class="logo-title">RADIAL</div>
            <div class="logo-subtitle">RADIOLOGY IMAGE RETRIEVAL</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-section">NAVIGATION</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
        background:#F5E9ED;
        color:#761F36;
        padding:11px 13px;
        border-radius:9px;
        font-size:13px;
        font-weight:750;
        margin-bottom:20px;">
        ◈ &nbsp; Dashboard
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-section">GALLERY INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-note">
        <b style="color:#761F36;">5,217 X-Ray Images</b><br>
        1,341 Normal images<br>
        3,876 Pneumonia images<br><br>
        <span style="color:#9B858D;">
        Two image categories are available
        in the retrieval gallery.
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.caption("RADIAL · Chest X-Ray Image Retrieval")
    st.caption("Version 1.0")


# =========================================================
# 12. MAIN DASHBOARD - HERO
# =========================================================

components.html("""
<!DOCTYPE html>
<html>
<head>
<style>
* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Arial, sans-serif;
}

.hero {
    background: linear-gradient(
        115deg,
        #5E162A 0%,
        #761F36 65%,
        #8A3048 100%
    );
    border-radius: 20px;
    padding: 38px 40px;
    min-height: 250px;
    position: relative;
    overflow: hidden;
    color: white;
}

.hero::after {
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.15);
    right: 45px;
    top: -100px;
}

.hero-eyebrow {
    color: #F2C94C;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 15px;
}

.hero-title {
    color: white;
    font-size: 42px;
    font-weight: 800;
    line-height: 1.15;
    margin-bottom: 15px;
}

.hero-description {
    color: #F8EDEF;
    font-size: 14px;
    line-height: 1.8;
    max-width: 650px;
}

.hero-tag {
    display: inline-block;
    background: #F2C94C;
    color: #5E162A;
    border-radius: 30px;
    padding: 8px 14px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-top: 19px;
}
</style>
</head>

<body>
    <div class="hero">
        <div class="hero-eyebrow">
            RADIOLOGY IMAGE ANALYSIS PLATFORM
        </div>

        <div class="hero-title">
            Chest X-Ray<br>
            Image Retrieval
        </div>

        <div class="hero-description">
            Explore visually similar chest X-ray images using
            deep learning feature extraction and cosine similarity.
            Select an image and discover its closest matches
            from the image gallery.
        </div>

        <div class="hero-tag">
            DEEP LEARNING · IMAGE RETRIEVAL
        </div>
    </div>
</body>
</html>
""", height=290, scrolling=False)


# =========================================================
# 13. STATISTICS
# =========================================================

st.markdown(
    '<div class="section-heading">Gallery Overview</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">Overview of the available image retrieval resources.</div>',
    unsafe_allow_html=True
)

stat1, stat2, stat3 = st.columns(3)

with stat1:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-label">TOTAL GALLERY IMAGES</div>
        <div class="stat-value">5,217</div>
        <div class="stat-description">Available X-ray images</div>
    </div>
    """, unsafe_allow_html=True)

with stat2:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-label">FEATURE EXTRACTORS</div>
        <div class="stat-value">03</div>
        <div class="stat-description">CNN · MobileNetV2 · DenseNet121</div>
    </div>
    """, unsafe_allow_html=True)

with stat3:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-label">IMAGE CATEGORIES</div>
        <div class="stat-value">02</div>
        <div class="stat-description">NORMAL · PNEUMONIA</div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 14. IMAGE RETRIEVAL WORKSPACE
# =========================================================

st.markdown(
    '<div class="section-heading">Image Retrieval Workspace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-caption">Upload your chest X-ray image and configure the retrieval process.</div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# SESSION STATE INITIALIZATION
# ---------------------------------------------------------

if "retrieval_results" not in st.session_state:
    st.session_state["retrieval_results"] = None

if "retrieval_signature" not in st.session_state:
    st.session_state["retrieval_signature"] = None

if "retrieval_time" not in st.session_state:
    st.session_state["retrieval_time"] = None


# ---------------------------------------------------------
# WORKSPACE LAYOUT
# ---------------------------------------------------------

upload_col, config_col = st.columns(
    [1.3, 0.9],
    gap="large"
)

uploaded_file = None
uploaded_image = None


# =========================================================
# LEFT PANEL - UPLOAD AND PREVIEW
# =========================================================

with upload_col:

    with st.container(border=True):

        st.markdown(
            '<div class="panel-heading">01. Upload X-Ray Image</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="panel-description">Select a chest X-ray image in JPG, JPEG, or PNG format.</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Choose X-ray image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="xray_upload"
        )

        if uploaded_file is not None:

            try:

                uploaded_image = Image.open(
                    BytesIO(uploaded_file.getvalue())
                ).convert("RGB")

                st.success("Image uploaded successfully.")

                st.markdown(
                    '<div class="panel-heading">Image Preview</div>',
                    unsafe_allow_html=True
                )

                preview_left, preview_center, preview_right = st.columns(
                    [1, 2, 1]
                )

                with preview_center:

                    st.image(
                        uploaded_image,
                        caption=uploaded_file.name,
                        width=320
                    )

                st.caption(
                    "Preview is displayed proportionally and resized to fit the workspace."
                )

            except Exception:

                st.error("Unable to read the uploaded image.")
                uploaded_image = None

        else:

            st.markdown("""
            <div style="
                background:#FBF9F8;
                border:1px dashed #DCCBD0;
                border-radius:12px;
                min-height:190px;
                display:flex;
                align-items:center;
                justify-content:center;
                text-align:center;
                color:#A4979C;
                font-size:12px;
                padding:20px;
                margin-top:12px;">
                <div>
                    <div style="font-size:35px;margin-bottom:10px;">🩻</div>
                    <b>No image selected</b><br>
                    Your uploaded X-ray image will appear here.
                </div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# RIGHT PANEL - RETRIEVAL SETTINGS
# =========================================================

with config_col:

    with st.container(border=True):

        st.markdown(
            '<div class="panel-heading">02. Retrieval Settings</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="panel-description">Configure the retrieval parameters before searching.</div>',
            unsafe_allow_html=True
        )

        selected_model = st.selectbox(
            "Feature Extractor",
            ["CNN", "MobileNetV2", "DenseNet121"],
            index=0,
            key="workspace_model"
        )

        top_k = st.selectbox(
            "Number of Results (Top-K)",
            [5, 10],
            index=0,
            key="workspace_top_k"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(f"""
        <div style="
            background:#F9F4F5;
            border:1px solid #EAD8DE;
            border-radius:11px;
            padding:14px;
            margin-bottom:15px;">

            <div style="
                color:#761F36;
                font-size:10px;
                font-weight:800;
                letter-spacing:1px;">
                CURRENT CONFIGURATION
            </div>

            <div style="
                color:#51464A;
                font-size:13px;
                font-weight:750;
                margin-top:10px;">
                {html.escape(selected_model)}
            </div>

            <div style="
                color:#8A8084;
                font-size:11px;
                margin-top:5px;">
                Top-{top_k} Results
            </div>

            <div style="
                color:#8A8084;
                font-size:11px;
                margin-top:4px;">
                Cosine Similarity
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            '<div style="font-size:11px;color:#8A8084;margin-bottom:10px;">Ready to compare your image with 5,217 gallery images.</div>',
            unsafe_allow_html=True
        )

        run_button = st.button(
            "⌕  Find Similar Images",
            type="primary",
            use_container_width=True,
            disabled=uploaded_image is None,
            key="run_retrieval"
        )


# =========================================================
# 15. SESSION SIGNATURE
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


# ---------------------------------------------------------
# CLEAR OLD RESULTS WHEN CONFIGURATION CHANGES
# ---------------------------------------------------------

if (
    current_signature is not None
    and st.session_state["retrieval_signature"] is not None
    and current_signature != st.session_state["retrieval_signature"]
):

    st.session_state["retrieval_results"] = None
    st.session_state["retrieval_signature"] = None
    st.session_state["retrieval_time"] = None


if current_signature is None:

    st.session_state["retrieval_results"] = None
    st.session_state["retrieval_signature"] = None
    st.session_state["retrieval_time"] = None


# =========================================================
# 16. RUN RETRIEVAL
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

        st.success("Image retrieval completed successfully.")

    except Exception as error:

        st.session_state["retrieval_results"] = None
        st.session_state["retrieval_signature"] = None
        st.session_state["retrieval_time"] = None

        st.error(
            f"An error occurred during retrieval: {error}"
        )


# =========================================================
# 17. DISPLAY RETRIEVAL RESULTS
# =========================================================

if (
    current_signature is not None
    and st.session_state["retrieval_signature"] == current_signature
    and st.session_state["retrieval_results"] is not None
):

    results = st.session_state["retrieval_results"]

    retrieval_time = st.session_state["retrieval_time"]

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">Retrieval Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-caption">Images ranked by their cosine similarity to the uploaded query image.</div>',
        unsafe_allow_html=True
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Retrieved Images",
        len(results)
    )

    metric2.metric(
        "Feature Extractor",
        selected_model
    )

    metric3.metric(
        "Processing Time",
        f"{retrieval_time:.2f} sec"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="panel-heading">Similar Image Gallery</div>',
        unsafe_allow_html=True
    )

    # FIVE IMAGES PER ROW

    for start in range(0, len(results), 5):

        result_row = results[start:start + 5]

        result_columns = st.columns(5, gap="medium")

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

                            <div style="margin-top:5px;">
                                <span class="{label_class}"
                                style="font-size:10px;font-weight:800;">
                                    {html.escape(str(result['Label']))}
                                </span>
                            </div>

                            <div class="result-score">
                                {result['Similarity'] * 100:.2f}%
                            </div>

                            <div style="
                                color:#A1979B;
                                font-size:9px;
                                margin-top:3px;">
                                Cosine Similarity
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
    # RESULTS TABLE
    # =====================================================

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Detailed Results</div>',
        unsafe_allow_html=True
    )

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

    # CSV DOWNLOAD

    csv_data = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="↓  Download Results (CSV)",
        data=csv_data,
        file_name="radial_retrieval_results.csv",
        mime="text/csv"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Important Note</b><br>
        The similarity score represents the feature similarity
        between the uploaded image and the retrieved gallery image.
        It does not represent diagnostic confidence and should not
        be interpreted as a medical diagnosis.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 18. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <hr>
    <b style="color:#761F36;">RADIAL</b>
    &nbsp; | &nbsp;
    Chest X-Ray Image Retrieval Platform
    <br><br>
    Developed for academic and research purposes.
</div>
""", unsafe_allow_html=True)
