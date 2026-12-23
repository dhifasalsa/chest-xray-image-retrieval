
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

MODEL_TOTAL = 3

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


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

/* Main layout */

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* Sidebar */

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

/* Sidebar navigation */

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

/* Headings */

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

/* Metric cards */

.metric-card {
    background: #FFFFFF;
    border: 1px solid #EEE6E6;
    border-left: 4px solid #F2C94C;
    border-radius: 12px;
    padding: 17px 18px;
    min-height: 112px;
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

/* General cards */

.info-card {
    background: #FFFFFF;
    border: 1px solid #EEE6E6;
    border-radius: 12px;
    padding: 18px;
    height: 100%;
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

/* Retrieval cards */

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #EAE2E3;
    border-radius: 12px;
}

/* Buttons */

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
    color: #FFFFFF !important;
}

/* Download */

.stDownloadButton > button {
    background: #F2C94C !important;
    color: #5E162A !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
}

/* Inputs */

.stSelectbox label,
.stSlider label,
.stFileUploader label {
    color: #51464A !important;
    font-weight: 700 !important;
    font-size: 12px !important;
}

/* Divider */

hr {
    border-color: #EAE2E3;
}

/* Result labels */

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

/* Footer */

.footer {
    text-align: center;
    color: #A39498;
    font-size: 10px;
    padding: 20px 0 5px 0;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HERO COMPONENT
# =========================================================

def show_hero(title, subtitle, eyebrow="RADIAL PLATFORM"):

    hero_html = f"""
    <div style="
        background: linear-gradient(115deg, #5E162A 0%, #761F36 65%, #91364D 100%);
        padding: 30px 34px;
        border-radius: 16px;
        position: relative;
        overflow: hidden;
        min-height: 165px;
        font-family: Arial, sans-serif;
    ">

        <div style="
            color: #F2C94C;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 2px;
            margin-bottom: 12px;
        ">
            {html.escape(eyebrow)}
        </div>

        <div style="
            color: white;
            font-size: 30px;
            font-weight: 800;
            margin-bottom: 9px;
        ">
            {html.escape(title)}
        </div>

        <div style="
            color: #F1DDE2;
            font-size: 13px;
            max-width: 680px;
            line-height: 1.7;
        ">
            {html.escape(subtitle)}
        </div>

        <div style="
            position: absolute;
            right: 35px;
            top: 15px;
            color: rgba(255,255,255,0.08);
            font-size: 105px;
            font-weight: 800;
        ">
            X
        </div>

        <div style="
            position: absolute;
            bottom: 0;
            right: 0;
            width: 110px;
            height: 5px;
            background: #F2C94C;
        ">
        </div>

    </div>
    """

    components.html(hero_html, height=185)


# =========================================================
# 5. HELPER COMPONENTS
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
# 7. IMAGE PREPROCESSING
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


# =========================================================
# 8. FEATURE EXTRACTION
# =========================================================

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
# 9. IMAGE RETRIEVAL
# =========================================================

def perform_retrieval(
    image,
    model_name,
    top_k,
    similarity_method
):

    model = load_model(model_name)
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

        relative_path = str(
            row["relative_path"]
        )

        filename = os.path.basename(
            relative_path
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
# 10. EXPERIMENT DATA HELPERS
# =========================================================

def find_column(dataframe, keywords):

    for column in dataframe.columns:

        normalized = str(column).lower().replace("_", "").replace(" ", "")

        for keyword in keywords:

            if keyword.lower().replace("_", "").replace(" ", "") in normalized:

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
    y_label
):

    if dataframe is None or dataframe.empty:

        st.info(
            f"Data untuk {chart_title} belum tersedia."
        )

        return

    metric_column = find_column(
        dataframe,
        metric_keywords
    )

    if metric_column is None:

        st.info(
            f"Kolom metrik untuk {chart_title} tidak ditemukan di CSV."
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
            f"Belum ada nilai numerik untuk {chart_title}."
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

    st.caption(y_label)


# =========================================================
# 11. SIDEBAR NAVIGATION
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
            "Dashboard",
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
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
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
            Chest X-Ray Image Retrieval Platform
            <br>
            CNN · MobileNetV2 · DenseNet121
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 12. DASHBOARD PAGE
# =========================================================

if page == "Dashboard":

    show_hero(
        "Chest X-Ray Image Retrieval",
        "A visual similarity-based retrieval platform for exploring chest X-ray images using deep learning feature extractors.",
        "WELCOME TO RADIAL"
    )

    st.write("")

    show_section_title(
        "System Overview",
        "Overview of the image retrieval system and its dataset."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "TOTAL GALLERY IMAGES",
            f"{GALLERY_TOTAL:,}",
            "Images available in gallery"
        )

    with col2:
        metric_card(
            "NORMAL IMAGES",
            f"{NORMAL_TOTAL:,}",
            "Normal chest X-ray"
        )

    with col3:
        metric_card(
            "PNEUMONIA IMAGES",
            f"{PNEUMONIA_TOTAL:,}",
            "Pneumonia chest X-ray"
        )

    with col4:
        metric_card(
            "FEATURE EXTRACTORS",
            MODEL_TOTAL,
            "Available deep learning models"
        )

    st.write("")
    show_section_title(
        "About RADIAL",
        "Understanding the platform and its main functions."
    )

    left, right = st.columns([1.25, 1])

    with left:

        info_card(
            "What is RADIAL?",
            "RADIAL is a chest X-ray image retrieval platform that finds visually similar images from a reference gallery. The system uses deep learning models to extract image features and compare them with stored gallery embeddings."
        )

    with right:

        info_card(
            "Purpose of the System",
            "This platform supports image exploration and model comparison through visual similarity retrieval. The retrieval results are not intended to replace professional medical interpretation."
        )

    st.write("")
    show_section_title(
        "How It Works",
        "The general workflow of the retrieval process."
    )

    steps = st.columns(4)

    step_data = [
        ("01", "Upload Image", "Upload a chest X-ray image as a query."),
        ("02", "Feature Extraction", "Extract image features using a selected model."),
        ("03", "Similarity Comparison", "Compare query features with gallery embeddings."),
        ("04", "View Results", "Display the most similar images.")
    ]

    for col, item in zip(steps, step_data):

        with col:

            st.markdown(
                f"""
                <div class="info-card">
                    <div style="
                        color:#F2C94C;
                        font-size:25px;
                        font-weight:800;
                    ">{item[0]}</div>

                    <div class="info-card-title">
                        {item[1]}
                    </div>

                    <div class="info-card-text">
                        {item[2]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")
    show_section_title(
        "Available Feature Extractors",
        "Three models are available for image feature extraction."
    )

    model_cols = st.columns(3)

    model_descriptions = [
        ("CNN", "Convolutional Neural Network", "128-dimensional embedding"),
        ("MobileNetV2", "Lightweight convolutional architecture", "1280-dimensional embedding"),
        ("DenseNet121", "Densely connected convolutional network", "1024-dimensional embedding")
    ]

    for col, item in zip(model_cols, model_descriptions):

        with col:

            info_card(
                item[0],
                f"{item[1]}. {item[2]}."
            )


# =========================================================
# 13. IMAGE RETRIEVAL PAGE
# =========================================================

elif page == "Image Retrieval":

    show_hero(
        "Image Retrieval",
        "Upload a chest X-ray image and retrieve the most visually similar images from the gallery.",
        "IMAGE SEARCH"
    )

    st.write("")

    show_section_title(
        "Custom Image Retrieval",
        "Configure the retrieval process and upload your query image."
    )

    # Compact configuration area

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
                [
                    "Cosine Similarity",
                    "Euclidean Distance"
                ]
            )

        st.caption(
            "Cosine Similarity: higher values indicate greater similarity. "
            "Euclidean Distance: lower values indicate greater similarity."
        )

    st.write("")

    upload_col, preview_col = st.columns([1.05, 1])

    with upload_col:

        st.markdown(
            "**Upload Query Image**"
        )

        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image",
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
                    <div style="
                        font-size:27px;
                        color:#761F36;
                        margin-bottom:8px;
                    ">＋</div>

                    <div style="
                        font-size:13px;
                        font-weight:700;
                        color:#761F36;
                    ">No image selected</div>

                    <div style="
                        font-size:11px;
                        margin-top:5px;
                    ">Upload a JPG or PNG image to begin.</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    with preview_col:

        st.markdown(
            "**Query Image Preview**"
        )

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
                    Image preview will appear here
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    find_col, clear_col = st.columns([1, 5])

    with find_col:

        find_clicked = st.button(
            "Find Similar Images",
            use_container_width=True
        )

    if uploaded_file is not None:

        if "retrieval_results" not in st.session_state:
            st.session_state.retrieval_results = None

        if "retrieval_signature" not in st.session_state:
            st.session_state.retrieval_signature = None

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

        if (
            st.session_state.retrieval_signature
            != current_signature
        ):

            st.session_state.retrieval_results = None

        if find_clicked:

            try:

                with st.spinner(
                    "Extracting features and searching the gallery..."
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
                    f"Retrieval failed: {error}"
                )

        results = st.session_state.retrieval_results

        if results is not None:

            st.write("")

            show_section_title(
                "Retrieval Results",
                f"Showing the top {len(results)} visually similar images."
            )

            # Summary information

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:
                metric_card(
                    "FEATURE EXTRACTOR",
                    selected_model,
                    "Selected model"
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
                    "Top-K results"
                )

            st.write("")

            # Results displayed in five columns

            for start in range(0, len(results), 5):

                row_results = results[start:start + 5]

                result_columns = st.columns(5)

                for col, result in zip(
                    result_columns,
                    row_results
                ):

                    with col:

                        with st.container(border=True):

                            try:

                                gallery_image = load_gallery_image(
                                    result["Label"],
                                    result["Filename"]
                                )

                                square_image = ImageOps.contain(
                                    gallery_image,
                                    (220, 220)
                                )

                                canvas = Image.new(
                                    "RGB",
                                    (220, 220),
                                    (245, 242, 241)
                                )

                                x = (220 - square_image.width) // 2
                                y = (220 - square_image.height) // 2

                                canvas.paste(
                                    square_image,
                                    (x, y)
                                )

                                st.image(
                                    canvas,
                                    width=220
                                )

                            except Exception:

                                st.warning(
                                    "Image unavailable"
                                )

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

                                score_text = (
                                    f'{result["Similarity"] * 100:.2f}%'
                                )

                                score_label = "Similarity"

                            else:

                                score_text = (
                                    f'{result["Distance"]:.4f}'
                                )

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

            # Results table

            st.write("")
            show_section_title(
                "Retrieval Summary",
                "Detailed information for each retrieved image."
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
            "Upload an image first to start the retrieval process."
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
            RADIAL retrieves images based on visual feature similarity.
            Similarity scores do not represent diagnostic confidence
            and should not be interpreted as a medical diagnosis.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 14. GALLERY OVERVIEW PAGE
# =========================================================

elif page == "Gallery Overview":

    show_hero(
        "Gallery Overview",
        "Explore the chest X-ray image collection used as the reference gallery for the retrieval system.",
        "DATASET INFORMATION"
    )

    st.write("")

    show_section_title(
        "Gallery Statistics",
        "Overview of the image collection."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "TOTAL IMAGES",
            f"{GALLERY_TOTAL:,}",
            "Reference gallery"
        )

    with col2:
        metric_card(
            "NORMAL",
            f"{NORMAL_TOTAL:,}",
            "Normal class"
        )

    with col3:
        metric_card(
            "PNEUMONIA",
            f"{PNEUMONIA_TOTAL:,}",
            "Pneumonia class"
        )

    st.write("")

    show_section_title(
        "Class Distribution",
        "Distribution of images in the gallery dataset."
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
                    {NORMAL_TOTAL:,} images
                </div>
                <hr>
                <div class="info-card-title">PNEUMONIA</div>
                <div style="
                    color:#B66B31;
                    font-size:25px;
                    font-weight:800;
                ">{pneumonia_percentage:.2f}%</div>
                <div class="info-card-text">
                    {PNEUMONIA_TOTAL:,} images
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    show_section_title(
        "Gallery Image Samples",
        "Examples of images stored in the reference gallery."
    )

    sample_cols = st.columns(2)

    sample_classes = [
        ("NORMAL", NORMAL_TOTAL),
        ("PNEUMONIA", PNEUMONIA_TOTAL)
    ]

    for col, (label, count) in zip(
        sample_cols,
        sample_classes
    ):

        with col:

            with st.container(border=True):

                st.markdown(
                    f"**{label}**"
                )

                st.caption(
                    f"{count:,} images in gallery"
                )

                try:

                    index_df = load_gallery_index()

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

                        st.image(
                            sample_image,
                            use_container_width=True
                        )

                        st.caption(
                            sample_filename
                        )

                    else:

                        st.info(
                            "No sample image found."
                        )

                except Exception as error:

                    st.info(
                        f"Gallery sample could not be loaded: {error}"
                    )

    st.write("")

    show_section_title(
        "Dataset Information",
        "Technical information about the gallery."
    )

    info_card(
        "Gallery Structure",
        "The gallery contains NORMAL and PNEUMONIA chest X-ray images. Each image is indexed through gallery_index.csv and has a corresponding feature embedding for each available feature extractor."
    )


# =========================================================
# 15. EXPERIMENT RESULTS PAGE
# =========================================================

elif page == "Experiment Results":

    show_hero(
        "Experiment Results",
        "Explore the experimental evaluation and performance comparison of CNN, MobileNetV2, and DenseNet121.",
        "MODEL EVALUATION"
    )

    st.write("")

    show_section_title(
        "Experimental Overview",
        "Performance comparison based on the experiment result files."
    )

    st.info(
        "The charts on this page use CSV experiment results stored in the Hugging Face dataset repository. Values are not generated or estimated by the dashboard."
    )

    # Load experiment data

    experiment_data = {}

    with st.spinner("Loading experiment result files..."):

        for title, filename in EXPERIMENT_FILES.items():

            try:

                experiment_data[title] = load_experiment_csv(
                    filename
                )

            except Exception:

                experiment_data[title] = None

    # File status

    with st.expander(
        "Experiment file status",
        expanded=False
    ):

        for title, filename in EXPERIMENT_FILES.items():

            if experiment_data[title] is not None:

                st.success(
                    f"{title}: successfully loaded"
                )

            else:

                st.warning(
                    f"{title}: file not found or could not be loaded"
                )

                st.caption(
                    filename
                )

    # Select main source

    main_data = experiment_data["Hasil Utama"]

    if main_data is None:

        main_data = experiment_data["Semua Metrik"]

    prepared_data = prepare_metric_data(
        main_data
    )

    st.write("")

    # Model comparison

    show_section_title(
        "Model Performance Comparison",
        "Compare retrieval evaluation metrics across the three feature extractors."
    )

    if prepared_data is not None:

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            show_experiment_chart(
                prepared_data,
                ["precision@10", "precision_at_10", "p@10"],
                "Precision@10",
                "Higher values indicate better precision among the top 10 retrieved images."
            )

        with metric_col2:

            show_experiment_chart(
                prepared_data,
                ["map@10", "map_at_10", "mean_average_precision"],
                "mAP@10",
                "Higher values indicate better ranking quality."
            )

        st.write("")

        metric_col3, metric_col4 = st.columns(2)

        with metric_col3:

            show_experiment_chart(
                prepared_data,
                ["recall@10", "recall_at_10", "r@10"],
                "Recall@10",
                "Higher values indicate better retrieval coverage."
            )

        with metric_col4:

            show_experiment_chart(
                prepared_data,
                ["ndcg@10", "ndcg_at_10"],
                "NDCG@10",
                "Higher values indicate better ranking quality."
            )

        st.write("")

        show_section_title(
            "Experiment Data Table",
            "Raw experiment data used in the comparison."
        )

        st.dataframe(
            main_data,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "The main experiment CSV has not been loaded or its model column could not be identified. Check the experiment file path and column names in the repository."
        )

    # All metrics data

    all_metrics_data = experiment_data["Semua Metrik"]

    if all_metrics_data is not None:

        st.write("")

        with st.expander(
            "View all experiment metrics",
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

    # Top 10 retrieval examples

    top10_data = experiment_data["Top 10 Retrieval"]

    if top10_data is not None:

        st.write("")

        show_section_title(
            "Top 10 Retrieval Examples",
            "Detailed records of retrieved images from the experiment."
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

    # Model information

    st.write("")

    show_section_title(
        "Evaluated Feature Extractors",
        "Models included in the experiment."
    )

    model_cols = st.columns(3)

    model_details = [
        ("CNN", "128 dimensions"),
        ("MobileNetV2", "1280 dimensions"),
        ("DenseNet121", "1024 dimensions")
    ]

    for col, item in zip(
        model_cols,
        model_details
    ):

        with col:

            info_card(
                item[0],
                f"Feature embedding: {item[1]}."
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
            Experiment metrics describe retrieval performance under
            the evaluation protocol used in the research. They should
            be interpreted separately from medical diagnostic performance.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 16. FOOTER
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
