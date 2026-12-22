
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
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RADIAL — Chest X-Ray Retrieval",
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
# 3. EDITORIAL DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

/* GLOBAL */
.stApp {
    background: #F5F7FA;
    color: #24344D;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

.block-container {
    max-width: 1500px;
    padding-top: 2.2rem;
    padding-bottom: 4rem;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E7EBF1;
}

section[data-testid="stSidebar"] > div {
    background: #FFFFFF;
}

section[data-testid="stSidebar"] * {
    color: #24344D;
}

.brand-area {
    padding: 12px 4px 25px;
}

.brand-logo {
    width: 43px;
    height: 43px;
    border-radius: 13px;
    background: #EAF1FF;
    color: #3478E5;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
    margin-bottom: 13px;
}

.brand-name {
    font-size: 22px;
    font-weight: 850;
    letter-spacing: 2px;
    color: #24344D;
}

.brand-caption {
    font-size: 9px;
    color: #8994A6;
    letter-spacing: 1.8px;
    margin-top: 4px;
}

.sidebar-heading {
    font-size: 9px;
    font-weight: 750;
    color: #9AA5B5;
    letter-spacing: 1.8px;
    margin: 25px 0 12px;
}

.sidebar-active {
    background: #EDF3FF;
    border-left: 3px solid #3478E5;
    border-radius: 7px;
    color: #3478E5;
    padding: 12px 13px;
    font-size: 12px;
    font-weight: 700;
}

.sidebar-about {
    color: #8994A6;
    font-size: 11px;
    line-height: 1.8;
}

/* EDITORIAL HEADER */
.eyebrow {
    color: #3478E5;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 2px;
    margin-bottom: 16px;
}

.hero-title {
    color: #24344D;
    font-size: clamp(35px, 4.5vw, 59px);
    line-height: 1.08;
    letter-spacing: -2.2px;
    font-weight: 780;
    margin: 0;
}

.hero-title span {
    color: #3478E5;
}

.hero-description {
    max-width: 580px;
    color: #8994A6;
    font-size: 13px;
    line-height: 1.9;
    margin-top: 17px;
}

.hero-number {
    color: #3478E5;
    font-size: 65px;
    font-weight: 800;
    letter-spacing: -4px;
    line-height: 1;
}

.hero-number-label {
    color: #8994A6;
    font-size: 10px;
    letter-spacing: 1.3px;
    font-weight: 650;
    margin-top: 10px;
}

/* EDITORIAL SECTIONS */
.section-index {
    font-size: 10px;
    color: #3478E5;
    font-weight: 750;
    letter-spacing: 1.5px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #24344D;
    letter-spacing: -0.5px;
}

.section-subtitle {
    font-size: 12px;
    color: #8994A6;
    line-height: 1.7;
}

/* DIVIDERS */
.editorial-line {
    border: none;
    border-top: 1px solid #E3E8EF;
    margin: 25px 0;
}

/* METRICS */
.stat-number {
    color: #24344D;
    font-size: 31px;
    font-weight: 780;
    letter-spacing: -1.5px;
}

.stat-label {
    color: #8994A6;
    font-size: 10px;
    font-weight: 650;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* UPLOAD AREA */
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #B9CBE8;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
    border: none;
}

[data-testid="stFileUploader"] label {
    color: #24344D !important;
}

/* IMAGE CANVAS */
.image-canvas {
    min-height: 240px;
    background: #FFFFFF;
    border: 1px solid #E7EBF1;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 25px;
}

.image-canvas-icon {
    font-size: 38px;
    margin-bottom: 12px;
}

.image-canvas-title {
    color: #24344D;
    font-weight: 700;
    font-size: 13px;
}

.image-canvas-subtitle {
    color: #8994A6;
    font-size: 11px;
    margin-top: 7px;
}

/* CONFIGURATION */
.config-label {
    color: #8994A6;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.3px;
    margin-bottom: 7px;
}

.config-value {
    color: #24344D;
    font-size: 14px;
    font-weight: 750;
}

/* BUTTONS */
.stButton > button {
    background: #3478E5;
    color: white !important;
    border: 1px solid #3478E5;
    border-radius: 8px;
    min-height: 46px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #245FBD;
    border-color: #245FBD;
    color: white !important;
}

.stDownloadButton > button {
    background: #FFFFFF;
    color: #3478E5 !important;
    border: 1px solid #D6E2F5;
    border-radius: 8px;
    min-height: 42px;
    font-weight: 650;
}

.stDownloadButton > button:hover {
    background: #EDF3FF;
    border-color: #3478E5;
}

/* INPUTS */
.stSelectbox label {
    color: #24344D !important;
    font-weight: 650;
    font-size: 11px;
}

div[data-baseweb="select"] > div {
    border-radius: 8px;
    border-color: #E3E8EF;
    background: #FFFFFF;
}

/* RESULT GALLERY */
.result-rank {
    color: #3478E5;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-top: 10px;
}

.result-name {
    color: #24344D;
    font-size: 12px;
    font-weight: 700;
    line-height: 1.5;
    overflow-wrap: anywhere;
}

.result-category {
    display: inline-block;
    background: #EAF1FF;
    color: #3478E5;
    border-radius: 5px;
    padding: 4px 8px;
    font-size: 9px;
    font-weight: 750;
    letter-spacing: 0.6px;
    margin: 7px 0;
}

.result-score {
    color: #24344D;
    font-size: 12px;
    font-weight: 750;
    margin-top: 6px;
}

/* NOTICE */
.notice {
    background: #EAF1FF;
    border-left: 3px solid #3478E5;
    border-radius: 5px;
    padding: 15px 17px;
    color: #536B91;
    font-size: 11px;
    line-height: 1.8;
}

/* TABLE */
[data-testid="stDataFrame"] {
    border: 1px solid #E7EBF1;
    border-radius: 10px;
    overflow: hidden;
}

/* FOOTER */
.footer {
    color: #8994A6;
    font-size: 10px;
    line-height: 1.8;
    padding-top: 18px;
    border-top: 1px solid #E3E8EF;
    margin-top: 45px;
}

/* HIDE DEFAULT CHROME */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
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

    embedding_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=EMBEDDING_FILES[model_name],
        repo_type="dataset"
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
        repo_type="dataset"
    )

    return pd.read_csv(index_path)


@st.cache_data(show_spinner=False)
def load_gallery_image(label, filename):

    image_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"gallery/{label}/{filename}",
        repo_type="dataset"
    )

    return Image.open(image_path).convert("RGB")


# =========================================================
# 5. PREPROCESSING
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

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

    elif model_name == "DenseNet121":

        image_array = tf.keras.applications.densenet.preprocess_input(
            image_array
        )

    # CNN already has its Rescaling layer.
    # No additional scaling is applied.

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
# 7. RETRIEVAL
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

        filename = (
            str(row["relative_path"])
            .replace("\\", "/")
            .split("/")[-1]
        )

        label = str(row["label"]).upper()

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": label,
            "Similarity": float(similarities[index])
        })

    return results


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand-area">
        <div class="brand-logo">🩻</div>
        <div class="brand-name">RADIAL</div>
        <div class="brand-caption">MEDICAL IMAGE INTELLIGENCE</div>
    </div>

    <div class="sidebar-heading">NAVIGATION</div>

    <div class="sidebar-active">
        ◈ &nbsp; Image Retrieval
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-heading">MODEL CONFIGURATION</div>',
        unsafe_allow_html=True
    )

    selected_model = st.selectbox(
        "Feature extractor",
        ["CNN", "MobileNetV2", "DenseNet121"],
        index=0
    )

    top_k = st.selectbox(
        "Number of results",
        [5, 10],
        index=0
    )

    st.markdown(
        '<div class="sidebar-heading">ABOUT THE PROJECT</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-about">
        RADIAL is a deep learning-based image
        retrieval platform for chest X-ray images.

        <br><br>

        It compares visual feature representations
        to retrieve similar reference images.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown("""
    <div style="
        border-top:1px solid #E7EBF1;
        padding-top:16px;
        color:#8994A6;
        font-size:10px;
        line-height:1.8;
    ">
        <b style="color:#24344D;">RADIAL / 2026</b><br>
        Research & Development<br>
        Chest X-Ray Image Retrieval
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. EDITORIAL HERO
# =========================================================

hero_left, hero_right = st.columns(
    [3.2, 1],
    vertical_alignment="center"
)

with hero_left:

    st.markdown("""
    <div class="eyebrow">
        MEDICAL IMAGING / DEEP LEARNING
    </div>

    <div class="hero-title">
        Chest X-Ray<br>
        Image <span>Retrieval.</span>
    </div>

    <div class="hero-description">
        Discover visually similar radiographic images
        through deep learning feature extraction.
        Upload an image, select a model, and explore
        the closest matches in the reference gallery.
    </div>
    """, unsafe_allow_html=True)

with hero_right:

    st.markdown("""
    <div style="
        border-left:1px solid #DCE3ED;
        padding:12px 0 12px 22px;
        margin-top:25px;
    ">
        <div class="hero-number">5,217</div>
        <div class="hero-number-label">
            REFERENCE IMAGES
        </div>
        <div style="
            color:#8994A6;
            font-size:11px;
            margin-top:12px;
        ">
            NORMAL / PNEUMONIA
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 10. EDITORIAL DATA STRIP
# =========================================================

st.markdown(
    '<hr class="editorial-line">',
    unsafe_allow_html=True
)

stat1, stat2, stat3 = st.columns(3)

with stat1:

    st.markdown("""
    <div class="stat-number">01</div>
    <div class="stat-label">UPLOAD QUERY IMAGE</div>
    """, unsafe_allow_html=True)

with stat2:

    st.markdown("""
    <div class="stat-number">02</div>
    <div class="stat-label">EXTRACT IMAGE FEATURES</div>
    """, unsafe_allow_html=True)

with stat3:

    st.markdown("""
    <div class="stat-number">03</div>
    <div class="stat-label">RETRIEVE SIMILAR IMAGES</div>
    """, unsafe_allow_html=True)


# =========================================================
# 11. UPLOAD WORKSPACE
# =========================================================

st.markdown(
    '<hr class="editorial-line">',
    unsafe_allow_html=True
)

upload_heading, upload_number = st.columns(
    [3, 1]
)

with upload_heading:

    st.markdown("""
    <div class="section-index">01 / IMAGE INPUT</div>
    <div class="section-title">Start with an X-ray image.</div>
    <div class="section-subtitle">
        Upload your query image to begin the retrieval process.
    </div>
    """, unsafe_allow_html=True)

with upload_number:

    st.markdown("""
    <div style="
        text-align:right;
        color:#A7B1BF;
        font-size:11px;
        letter-spacing:1px;
        padding-top:12px;
    ">
        QUERY IMAGE
    </div>
    """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)

upload_col, preview_col = st.columns(
    [1, 1.2],
    gap="large"
)

uploaded_file = None

with upload_col:

    st.markdown(
        "**UPLOAD IMAGE**"
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Select a chest X-ray image from your device.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose X-ray image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div style="
        color:#8994A6;
        font-size:11px;
        line-height:1.8;
    ">
        <b style="color:#24344D;">SUPPORTED FORMATS</b><br>
        JPG &nbsp; / &nbsp; JPEG &nbsp; / &nbsp; PNG
        <br><br>
        <b style="color:#24344D;">IMAGE PROCESSING</b><br>
        Images are converted to RGB and resized
        to 224 × 224 pixels before feature extraction.
    </div>
    """, unsafe_allow_html=True)


with preview_col:

    st.markdown(
        "**IMAGE PREVIEW**"
    )

    if uploaded_file is not None:

        preview_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            preview_image,
            use_container_width=True
        )

        st.caption(
            f"Selected file · {uploaded_file.name}"
        )

    else:

        st.markdown("""
        <div class="image-canvas">
            <div>
                <div class="image-canvas-icon">⌗</div>
                <div class="image-canvas-title">
                    Your image will appear here
                </div>
                <div class="image-canvas-subtitle">
                    Upload an image to see the preview
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 12. RETRIEVAL SETTINGS
# =========================================================

st.markdown(
    '<hr class="editorial-line">',
    unsafe_allow_html=True
)

st.markdown("""
<div class="section-index">02 / RETRIEVAL SETTINGS</div>
<div class="section-title">Configure your search.</div>
<div class="section-subtitle">
    Choose the feature extractor and the number of similar images.
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

cfg1, cfg2, cfg3 = st.columns(
    [1, 1, 1]
)

with cfg1:

    st.markdown("""
    <div class="config-label">FEATURE EXTRACTOR</div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="config-value">{selected_model}</div>',
        unsafe_allow_html=True
    )

with cfg2:

    st.markdown("""
    <div class="config-label">SIMILARITY METHOD</div>
    <div class="config-value">Cosine Similarity</div>
    """, unsafe_allow_html=True)

with cfg3:

    st.markdown("""
    <div class="config-label">RESULT LIMIT</div>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="config-value">Top {top_k}</div>',
        unsafe_allow_html=True
    )

st.markdown("<br>", unsafe_allow_html=True)

search_col, search_note = st.columns(
    [1, 2]
)

with search_col:

    search_button = st.button(
        "Find Similar Images  →",
        use_container_width=True,
        disabled=uploaded_file is None
    )

with search_note:

    st.markdown("""
    <div style="
        color:#8994A6;
        font-size:11px;
        padding-top:14px;
    ">
        Retrieval uses cosine similarity between
        the query feature vector and gallery embeddings.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 13. RUN RETRIEVAL
# =========================================================

if search_button and uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    file_hash = hashlib.md5(
        file_bytes
    ).hexdigest()

    signature = (
        file_hash,
        selected_model,
        top_k
    )

    st.session_state["retrieval_signature"] = signature

    st.session_state.pop(
        "retrieval_results",
        None
    )

    try:

        query_image = Image.open(
            uploaded_file
        ).convert("RGB")

        with st.spinner(
            f"Extracting features using {selected_model}..."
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

        st.success(
            "Retrieval completed successfully."
        )

    except Exception as error:

        st.session_state.pop(
            "retrieval_results",
            None
        )

        st.error(
            "Unable to complete image retrieval."
        )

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
            '<hr class="editorial-line">',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="section-index">03 / RETRIEVAL OUTPUT</div>
        <div class="section-title">Similar images, discovered.</div>
        <div class="section-subtitle">
            Ranked reference images based on their feature similarity
            to the uploaded query.
        </div>
        """, unsafe_allow_html=True)

        elapsed_time = st.session_state.get(
            "retrieval_time",
            0
        )

        st.markdown("<br>", unsafe_allow_html=True)

        res1, res2, res3 = st.columns(3)

        with res1:

            st.markdown("""
            <div class="config-label">RESULTS FOUND</div>
            """, unsafe_allow_html=True)

            st.markdown(
                f'<div class="stat-number">{len(retrieval_results):02d}</div>',
                unsafe_allow_html=True
            )

        with res2:

            st.markdown("""
            <div class="config-label">MODEL USED</div>
            """, unsafe_allow_html=True)

            st.markdown(
                f'<div class="stat-number" style="font-size:23px;">{selected_model}</div>',
                unsafe_allow_html=True
            )

        with res3:

            st.markdown("""
            <div class="config-label">PROCESSING TIME</div>
            """, unsafe_allow_html=True)

            st.markdown(
                f'<div class="stat-number">{elapsed_time:.2f}<span style="font-size:14px;">s</span></div>',
                unsafe_allow_html=True
            )


        # -------------------------------------------------
        # RESULT GALLERY
        # -------------------------------------------------

        st.markdown("<br>", unsafe_allow_html=True)

        for start in range(
            0,
            len(retrieval_results),
            5
        ):

            batch = retrieval_results[
                start:start + 5
            ]

            columns = st.columns(
                len(batch),
                gap="medium"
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

                        st.markdown(
                            f"""
                            <div class="result-rank">
                                RESULT / {result['Rank']:02d}
                            </div>
                            <div class="result-name">
                                {result['Filename']}
                            </div>
                            <div class="result-category">
                                {result['Label']}
                            </div>
                            <div class="result-score">
                                {result['Similarity'] * 100:.2f}% similarity
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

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
                            f"Could not load {result['Filename']}"
                        )


        # -------------------------------------------------
        # RESULT DATA
        # -------------------------------------------------

        st.markdown(
            '<hr class="editorial-line">',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="section-index">RESULT DETAILS</div>
        <div class="section-title">Retrieval overview.</div>
        <div class="section-subtitle">
            A structured summary of the retrieved gallery images.
        </div>
        """, unsafe_allow_html=True)

        results_df = pd.DataFrame(
            retrieval_results
        )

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
            hide_index=True
        )

        csv_data = display_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "↓  Export retrieval results",
            data=csv_data,
            file_name="radial_retrieval_results.csv",
            mime="text/csv"
        )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="notice">
            <b>Research disclaimer</b><br>
            Similarity scores represent feature similarity
            between the uploaded image and reference gallery images.
            They are not diagnostic probabilities or clinical
            confidence scores. This application is intended for
            research and image retrieval purposes, not as a
            replacement for professional medical interpretation.
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <b style="color:#3478E5; letter-spacing:1px;">RADIAL</b>
    &nbsp; / &nbsp; CHEST X-RAY IMAGE RETRIEVAL
    <br>
    Deep Learning Based Medical Image Retrieval
    <br>
    Research Interface · 2026
</div>
""", unsafe_allow_html=True)
