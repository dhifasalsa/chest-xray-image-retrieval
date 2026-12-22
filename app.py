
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
    page_title="RADIAL | Chest X-Ray Retrieval",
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
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F3F5F9;
    color: #24344D;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E9EDF3;
}

section[data-testid="stSidebar"] > div {
    background-color: #FFFFFF;
}

section[data-testid="stSidebar"] * {
    color: #24344D;
}

/* Sidebar divider */
.sidebar-divider {
    border: none;
    border-top: 1px solid #E9EDF3;
    margin: 22px 0;
}

/* Brand */
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 8px 2px 22px 2px;
}

.brand-icon {
    width: 42px;
    height: 42px;
    background: #EAF1FF;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
}

.brand-name {
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 1.5px;
    color: #3478E5;
}

.brand-subtitle {
    font-size: 10px;
    color: #8994A6;
    letter-spacing: 1.2px;
    margin-top: 1px;
}

/* Sidebar section */
.sidebar-label {
    font-size: 10px;
    font-weight: 700;
    color: #8994A6;
    letter-spacing: 1.5px;
    margin-bottom: 12px;
}

/* Hero */
.hero {
    background: #FFFFFF;
    border: 1px solid #E9EDF3;
    border-radius: 20px;
    padding: 25px 28px;
    margin-bottom: 22px;
}

.hero-eyebrow {
    color: #3478E5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-bottom: 8px;
}

.hero-title {
    font-size: 27px;
    font-weight: 750;
    color: #24344D;
    margin: 0;
    line-height: 1.3;
}

.hero-description {
    color: #8994A6;
    font-size: 13px;
    margin-top: 8px;
    line-height: 1.7;
}

/* Section headings */
.section-heading {
    font-size: 17px;
    font-weight: 700;
    color: #24344D;
    margin-bottom: 4px;
}

.section-description {
    font-size: 12px;
    color: #8994A6;
    margin-bottom: 16px;
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E9EDF3;
    border-radius: 16px;
    padding: 19px 20px;
    min-height: 105px;
}

.metric-label {
    font-size: 11px;
    color: #8994A6;
    font-weight: 600;
    margin-bottom: 9px;
}

.metric-value {
    font-size: 25px;
    font-weight: 750;
    color: #24344D;
}

.metric-note {
    font-size: 10px;
    color: #8994A6;
    margin-top: 4px;
}

/* Streamlit containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E9EDF3;
    border-radius: 16px;
}

/* Buttons */
.stButton > button {
    background-color: #3478E5;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    font-weight: 650;
    min-height: 43px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background-color: #2466CF;
    color: #FFFFFF !important;
    border: none;
}

/* Download button */
.stDownloadButton > button {
    background: #EAF1FF;
    color: #3478E5 !important;
    border: 1px solid #D7E5FF;
    border-radius: 10px;
    font-weight: 650;
    min-height: 40px;
}

.stDownloadButton > button:hover {
    background: #DCE8FF;
    border-color: #BFD4FF;
}

/* Inputs */
.stSelectbox label,
.stFileUploader label {
    color: #24344D !important;
    font-weight: 600;
    font-size: 12px;
}

div[data-baseweb="select"] > div {
    border-radius: 9px;
    border-color: #E9EDF3;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #F8FAFD;
    border: 1px dashed #B9CBE8;
    border-radius: 12px;
    padding: 12px;
}

/* Image result */
.result-title {
    font-size: 13px;
    font-weight: 700;
    color: #24344D;
    margin-top: 8px;
}

.result-label {
    display: inline-block;
    background: #EAF1FF;
    color: #3478E5;
    font-size: 10px;
    font-weight: 700;
    padding: 4px 9px;
    border-radius: 20px;
    margin: 5px 0;
}

.result-score {
    color: #3478E5;
    font-size: 12px;
    font-weight: 700;
}

/* Info box */
.info-box {
    background: #EAF1FF;
    border: 1px solid #D7E5FF;
    border-radius: 12px;
    padding: 13px 16px;
    color: #365B91;
    font-size: 11px;
    line-height: 1.7;
}

/* Footer */
.footer {
    border-top: 1px solid #E9EDF3;
    margin-top: 35px;
    padding-top: 17px;
    text-align: center;
    color: #8994A6;
    font-size: 10px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #E9EDF3;
    border-radius: 12px;
    overflow: hidden;
}

/* Hide Streamlit menu */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD MODEL AND DATA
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

    image = Image.open(image_path).convert("RGB")

    return image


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

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

    elif model_name == "DenseNet121":

        image_array = tf.keras.applications.densenet.preprocess_input(
            image_array
        )

    # CNN uses its own Rescaling layer.
    # Do not apply external scaling to CNN input.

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

    feature = np.asarray(
        feature,
        dtype=np.float32
    )

    return feature.reshape(1, -1)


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
            "Jumlah gallery embeddings tidak sama dengan gallery index."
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

        filename = str(
            row["relative_path"]
        ).replace("\\", "/").split("/")[-1]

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
    <div class="brand">
        <div class="brand-icon">🩻</div>
        <div>
            <div class="brand-name">RADIAL</div>
            <div class="brand-subtitle">MEDICAL IMAGE RETRIEVAL</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-label">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
        background:#EAF1FF;
        border-radius:10px;
        padding:12px 13px;
        color:#3478E5;
        font-size:13px;
        font-weight:700;
    ">
        🩻 &nbsp; Image Retrieval
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<hr class="sidebar-divider">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-label">RETRIEVAL SETTINGS</div>',
        unsafe_allow_html=True
    )

    selected_model = st.selectbox(
        "Feature Extraction Model",
        options=[
            "CNN",
            "MobileNetV2",
            "DenseNet121"
        ],
        index=0,
        help="Select the model used to extract image features."
    )

    top_k = st.selectbox(
        "Number of Results",
        options=[5, 10],
        index=0,
        help="Choose how many similar images to retrieve."
    )

    st.markdown(
        '<hr class="sidebar-divider">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-label">ABOUT RADIAL</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div style="
        color:#8994A6;
        font-size:11px;
        line-height:1.8;
    ">
        RADIAL is a chest X-ray image retrieval
        application that identifies visually
        similar images using deep learning
        feature representations.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div style="
        background:#F3F5F9;
        border-radius:10px;
        padding:12px;
        font-size:10px;
        color:#8994A6;
        line-height:1.7;
    ">
        <b style="color:#24344D;">Research Project</b><br>
        Deep Learning Based Image Retrieval<br>
        Chest X-Ray Dataset
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. MAIN HEADER
# =========================================================

st.markdown("""
<div class="hero">

    <div class="hero-eyebrow">
        MEDICAL IMAGING • AI RESEARCH PLATFORM
    </div>

    <div class="hero-title">
        Chest X-Ray Image Retrieval
    </div>

    <div class="hero-description">
        Find visually similar chest X-ray images using
        deep learning-based feature extraction and
        cosine similarity matching.
    </div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 10. DATASET INFORMATION
# =========================================================

metric_1, metric_2, metric_3 = st.columns(3)

with metric_1:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">TOTAL GALLERY IMAGES</div>
        <div class="metric-value">5,217</div>
        <div class="metric-note">Available reference images</div>
    </div>
    """, unsafe_allow_html=True)


with metric_2:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">IMAGE CATEGORIES</div>
        <div class="metric-value">02</div>
        <div class="metric-note">Normal and Pneumonia</div>
    </div>
    """, unsafe_allow_html=True)


with metric_3:

    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">FEATURE EXTRACTORS</div>
        <div class="metric-value">03</div>
        <div class="metric-note">CNN, MobileNetV2, DenseNet121</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# 11. UPLOAD AND PREVIEW
# =========================================================

st.markdown(
    '<div class="section-heading">Image Workspace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Upload a chest X-ray image to find similar images '
    'from the reference gallery.'
    '</div>',
    unsafe_allow_html=True
)

upload_col, preview_col = st.columns(
    [1, 1],
    gap="large"
)

uploaded_file = None

with upload_col:

    with st.container(border=True):

        st.markdown(
            "#### 📤 Upload X-Ray Image"
        )

        st.caption(
            "Select an image in JPG, JPEG, or PNG format."
        )

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        st.markdown(
            """
            <div style="
                color:#8994A6;
                font-size:11px;
                margin-top:8px;
            ">
                Supported formats: JPG, JPEG, PNG
            </div>
            """,
            unsafe_allow_html=True
        )


with preview_col:

    with st.container(border=True):

        st.markdown(
            "#### 🖼️ Image Preview"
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
                f"File: {uploaded_file.name}"
            )

        else:

            st.markdown("""
            <div style="
                background:#F8FAFD;
                border:1px dashed #D6DFEC;
                border-radius:12px;
                min-height:210px;
                display:flex;
                align-items:center;
                justify-content:center;
                text-align:center;
                color:#8994A6;
                font-size:12px;
                padding:20px;
            ">
                <div>
                    <div style="font-size:32px;">🩻</div>
                    <div style="margin-top:10px;">
                        Uploaded X-ray image<br>
                        will appear here
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 12. RETRIEVAL CONFIGURATION
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    '<div class="section-heading">Retrieval Configuration</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Review the selected model and retrieval settings '
    'before starting the search.'
    '</div>',
    unsafe_allow_html=True
)

config_col1, config_col2, config_col3 = st.columns(3)

with config_col1:

    with st.container(border=True):

        st.caption("FEATURE EXTRACTOR")

        st.markdown(
            f"**{selected_model}**"
        )

        st.caption(
            "Deep learning model"
        )


with config_col2:

    with st.container(border=True):

        st.caption("RETRIEVAL METHOD")

        st.markdown(
            "**Cosine Similarity**"
        )

        st.caption(
            "Feature vector comparison"
        )


with config_col3:

    with st.container(border=True):

        st.caption("TOP-K RESULTS")

        st.markdown(
            f"**{top_k} Images**"
        )

        st.caption(
            "Most similar gallery images"
        )


st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# 13. START RETRIEVAL
# =========================================================

search_col1, search_col2 = st.columns(
    [1, 3]
)

with search_col1:

    search_button = st.button(
        "🔍  Find Similar Images",
        use_container_width=True,
        disabled=uploaded_file is None
    )


if uploaded_file is None:

    st.info(
        "Upload a chest X-ray image first to start the retrieval process."
    )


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

    try:

        query_image = Image.open(
            uploaded_file
        ).convert("RGB")

        with st.spinner(
            f"Processing image with {selected_model}..."
        ):

            start_time = time.time()

            retrieval_results = perform_retrieval(
                query_image,
                selected_model,
                top_k
            )

            elapsed_time = time.time() - start_time

        st.session_state["retrieval_results"] = retrieval_results
        st.session_state["retrieval_time"] = elapsed_time

        st.success(
            "Image retrieval completed successfully."
        )

    except Exception as error:

        st.session_state.pop(
            "retrieval_results",
            None
        )

        st.error(
            "An error occurred during image retrieval."
        )

        st.exception(error)


# =========================================================
# 14. DISPLAY RETRIEVAL RESULTS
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

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            '<div class="section-heading">Retrieval Results</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-description">'
            'The following images are ranked according to '
            'their cosine similarity with the uploaded image.'
            '</div>',
            unsafe_allow_html=True
        )

        elapsed_time = st.session_state.get(
            "retrieval_time",
            0
        )

        result_metric_1, result_metric_2, result_metric_3 = st.columns(3)

        with result_metric_1:

            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">RETRIEVED IMAGES</div>
                <div class="metric-value">
                    {}
                </div>
                <div class="metric-note">Top-K results</div>
            </div>
            """.format(len(retrieval_results)), unsafe_allow_html=True)

        with result_metric_2:

            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">SELECTED MODEL</div>
                <div class="metric-value" style="font-size:20px;">
                    {}
                </div>
                <div class="metric-note">Feature extractor</div>
            </div>
            """.format(selected_model), unsafe_allow_html=True)

        with result_metric_3:

            st.markdown("""
            <div class="metric-card">
                <div class="metric-label">PROCESSING TIME</div>
                <div class="metric-value" style="font-size:20px;">
                    {:.2f}s
                </div>
                <div class="metric-note">Retrieval execution time</div>
            </div>
            """.format(elapsed_time), unsafe_allow_html=True)


        # -------------------------------------------------
        # IMAGE GALLERY
        # -------------------------------------------------

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            "#### Similar Image Gallery"
        )

        st.caption(
            "Images are displayed from the highest to the lowest similarity score."
        )

        for start in range(
            0,
            len(retrieval_results),
            5
        ):

            batch_results = retrieval_results[
                start:start + 5
            ]

            columns = st.columns(
                len(batch_results)
            )

            for col, result in zip(
                columns,
                batch_results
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
                            f"**Rank #{result['Rank']}**"
                        )

                        st.markdown(
                            f"""
                            <span class="result-label">
                                {result['Label']}
                            </span>
                            """,
                            unsafe_allow_html=True
                        )

                        score_percentage = (
                            result["Similarity"] * 100
                        )

                        st.markdown(
                            f"""
                            <div class="result-score">
                                Similarity: {score_percentage:.2f}%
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
                            f"Unable to load image: {result['Filename']}"
                        )


        # -------------------------------------------------
        # RESULTS TABLE
        # -------------------------------------------------

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            "#### Retrieval Summary"
        )

        st.caption(
            "Detailed information about the retrieved images."
        )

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


        # -------------------------------------------------
        # CSV DOWNLOAD
        # -------------------------------------------------

        csv_data = display_df.to_csv(
            index=False
        ).encode("utf-8")

        download_col, empty_col = st.columns(
            [1, 3]
        )

        with download_col:

            st.download_button(
                label="⬇ Download Results CSV",
                data=csv_data,
                file_name="radial_retrieval_results.csv",
                mime="text/csv",
                use_container_width=True
            )


        # -------------------------------------------------
        # DISCLAIMER
        # -------------------------------------------------

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box">
            <b>Research and Clinical Disclaimer</b><br>
            Similarity scores represent feature similarity between
            the uploaded image and gallery images. They are not
            diagnostic probabilities, clinical confidence scores,
            or a substitute for professional medical interpretation.
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    RADIAL — Chest X-Ray Image Retrieval System
    <br>
    Deep Learning Based Medical Image Retrieval
</div>
""", unsafe_allow_html=True)
