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
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RADIAL | Chest X-Ray Retrieval",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. HUGGING FACE CONFIGURATION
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

/* ================= GLOBAL ================= */

.stApp {
    background-color: #F8F6F5;
    color: #342D30;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

h1, h2, h3, h4 {
    color: #4D1B2B;
}

p {
    color: #655B5F;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #EDE5E7;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

/* ================= SIDEBAR ================= */

.sidebar-logo {
    background: linear-gradient(135deg, #761F36, #5E162A);
    color: white;
    border-radius: 15px;
    padding: 17px 15px;
    margin-bottom: 25px;
}

.sidebar-logo-title {
    font-size: 23px;
    font-weight: 850;
    letter-spacing: 2px;
}

.sidebar-logo-subtitle {
    font-size: 10px;
    color: #F5DCE3;
    letter-spacing: 1.4px;
    margin-top: 5px;
}

.sidebar-section {
    color: #9A858C;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-top: 22px;
    margin-bottom: 10px;
}

.sidebar-info {
    background: #F8F3F4;
    border: 1px solid #EFE3E6;
    border-radius: 12px;
    padding: 13px;
    margin-top: 8px;
}

.sidebar-info-label {
    font-size: 10px;
    color: #9A858C;
    font-weight: 700;
    letter-spacing: .7px;
}

.sidebar-info-value {
    color: #761F36;
    font-size: 19px;
    font-weight: 800;
    margin-top: 3px;
}

/* ================= HERO ================= */

.hero {
    background: linear-gradient(115deg, #5E162A 0%, #761F36 55%, #8B354D 100%);
    border-radius: 20px;
    padding: 34px 38px;
    color: white;
    position: relative;
    overflow: hidden;
    min-height: 220px;
}

.hero-label {
    color: #F2C94C;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 15px;
}

.hero-title {
    color: white;
    font-size: 34px;
    font-weight: 850;
    line-height: 1.2;
    margin-bottom: 12px;
}

.hero-description {
    color: #F3E5E9;
    font-size: 13px;
    line-height: 1.7;
    max-width: 650px;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,.12);
    border: 1px solid rgba(255,255,255,.2);
    color: #FFF5F7;
    border-radius: 20px;
    padding: 7px 13px;
    font-size: 10px;
    font-weight: 700;
    margin-top: 18px;
}

/* ================= SECTION ================= */

.section-heading {
    color: #5E162A;
    font-size: 19px;
    font-weight: 800;
    margin-top: 27px;
    margin-bottom: 4px;
}

.section-description {
    color: #8A8084;
    font-size: 12px;
    margin-bottom: 17px;
}

/* ================= STATISTICS ================= */

.stat-card {
    background: white;
    border: 1px solid #EEE7E8;
    border-left: 4px solid #F2C94C;
    border-radius: 13px;
    padding: 17px 18px;
    min-height: 95px;
}

.stat-label {
    color: #94878B;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
}

.stat-value {
    color: #5E162A;
    font-size: 25px;
    font-weight: 850;
    margin-top: 7px;
}

.stat-note {
    color: #A69A9E;
    font-size: 10px;
    margin-top: 2px;
}

/* ================= PANELS ================= */

.panel {
    background: #FFFFFF;
    border: 1px solid #EEE6E8;
    border-radius: 16px;
    padding: 20px;
    min-height: 100%;
}

.panel-title {
    color: #5E162A;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 5px;
}

.panel-description {
    color: #968A8E;
    font-size: 11px;
    margin-bottom: 15px;
}

/* ================= UPLOADER ================= */

[data-testid="stFileUploader"] {
    background: #FCFAFA;
    border: 1.5px dashed #D9BEC6;
    border-radius: 13px;
    padding: 12px;
}

[data-testid="stFileUploader"]:hover {
    border-color: #761F36;
}

[data-testid="stFileUploader"] section {
    background: transparent;
}

[data-testid="stFileUploader"] button {
    border-radius: 8px;
}

/* ================= SELECTBOX ================= */

.stSelectbox label {
    color: #5E162A !important;
    font-size: 12px !important;
    font-weight: 750 !important;
}

.stSelectbox div[data-baseweb="select"] > div {
    border-radius: 9px;
    border-color: #E6D9DD;
    background: white;
}

/* ================= BUTTON ================= */

.stButton > button {
    background: #761F36;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    min-height: 48px;
    font-weight: 750;
    transition: .2s ease;
}

.stButton > button:hover {
    background: #5E162A;
    color: white;
    border: none;
}

.stButton > button:disabled {
    background: #C9B8BD;
    color: white;
}

/* ================= RESULT CARDS ================= */

.result-card {
    background: white;
    border: 1px solid #EEE6E8;
    border-radius: 13px;
    padding: 10px;
    margin-bottom: 12px;
}

.result-rank {
    color: #761F36;
    font-size: 10px;
    font-weight: 850;
    letter-spacing: 1px;
    margin-bottom: 8px;
}

.result-label {
    display: inline-block;
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 9px;
    font-weight: 800;
    margin-top: 7px;
}

.label-normal {
    color: #28734D;
    background: #E8F5ED;
}

.label-pneumonia {
    color: #A65B21;
    background: #FFF0DF;
}

.result-similarity {
    color: #5E162A;
    font-size: 14px;
    font-weight: 850;
    margin-top: 8px;
}

.result-filename {
    color: #93878B;
    font-size: 9px;
    margin-top: 5px;
    word-break: break-word;
}

/* ================= INFO ================= */

.info-box {
    background: #FFF8E5;
    border: 1px solid #F3E5B7;
    border-radius: 11px;
    padding: 13px 16px;
    color: #806B30;
    font-size: 11px;
    line-height: 1.7;
    margin-top: 18px;
}

/* ================= DATAFRAME ================= */

[data-testid="stDataFrame"] {
    border: 1px solid #EEE6E8;
    border-radius: 10px;
    overflow: hidden;
}

/* ================= FOOTER ================= */

.footer {
    border-top: 1px solid #EAE1E3;
    margin-top: 40px;
    padding-top: 18px;
    text-align: center;
    color: #A3979B;
    font-size: 10px;
    letter-spacing: .4px;
}

/* ================= IMAGE ================= */

[data-testid="stImage"] img {
    object-fit: contain;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD MODEL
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


# =========================================================
# 5. LOAD EMBEDDINGS
# =========================================================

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


# =========================================================
# 6. LOAD GALLERY INDEX
# =========================================================

@st.cache_data(show_spinner=False)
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
# 8. IMAGE PREPROCESSING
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
# 9. FEATURE EXTRACTION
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
    ).reshape(1, -1)

    return feature


# =========================================================
# 10. IMAGE RETRIEVAL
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

    similarities = cosine_similarity(
        query_feature,
        gallery_embeddings
    )[0]

    ranked_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    results = []

    for rank, idx in enumerate(ranked_indices, start=1):

        row = gallery_index.iloc[idx]

        filename = str(
            row["relative_path"]
        ).replace("\\", "/").split("/")[-1]

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": row["label"],
            "Similarity": float(similarities[idx])
        })

    return results


# =========================================================
# 11. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-title">RADIAL</div>
        <div class="sidebar-logo-subtitle">
            RADIOLOGY IMAGE ANALYSIS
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
        border-radius:9px;
        padding:11px 13px;
        font-size:12px;
        font-weight:800;
        margin-bottom:8px;">
        ◈ &nbsp; Image Retrieval
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="
        color:#82777B;
        border-radius:9px;
        padding:10px 13px;
        font-size:12px;">
        ▦ &nbsp; Gallery Information
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-section">GALLERY OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div class="sidebar-info">
        <div class="sidebar-info-label">TOTAL X-RAY IMAGES</div>
        <div class="sidebar-info-value">{GALLERY_TOTAL:,}</div>
    </div>

    <div class="sidebar-info">
        <div class="sidebar-info-label">AVAILABLE FEATURE EXTRACTORS</div>
        <div class="sidebar-info-value">{MODEL_TOTAL}</div>
    </div>

    <div class="sidebar-info">
        <div class="sidebar-info-label">IMAGE RESOLUTION</div>
        <div class="sidebar-info-value">224 × 224</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="sidebar-section">ABOUT RADIAL</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "RADIAL is an image retrieval platform "
        "for finding visually similar chest X-ray images."
    )

    st.markdown("---")

    st.caption("RADIAL · Academic Research Project")


# =========================================================
# 12. HERO SECTION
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
        padding: 0;
        font-family: Arial, sans-serif;
        background: transparent;
    }

    .hero {
        background: linear-gradient(
            115deg,
            #5E162A 0%,
            #761F36 55%,
            #8B354D 100%
        );
        border-radius: 20px;
        padding: 34px 38px;
        color: white;
        min-height: 220px;
        overflow: hidden;
        position: relative;
    }

    .hero-label {
        color: #F2C94C;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 15px;
    }

    .hero-title {
        color: white;
        font-size: 34px;
        font-weight: 850;
        line-height: 1.2;
        margin-bottom: 12px;
    }

    .hero-description {
        color: #F3E5E9;
        font-size: 13px;
        line-height: 1.7;
        max-width: 650px;
    }

    .hero-tag {
        display: inline-block;
        background: rgba(255,255,255,.12);
        border: 1px solid rgba(255,255,255,.2);
        color: #FFF5F7;
        border-radius: 20px;
        padding: 7px 13px;
        font-size: 10px;
        font-weight: 700;
        margin-top: 18px;
    }

    .hero-decoration {
        position: absolute;
        right: 35px;
        top: 25px;
        font-size: 105px;
        color: rgba(255,255,255,.07);
        font-weight: bold;
    }
</style>
</head>

<body>
    <div class="hero">
        <div class="hero-label">
            MEDICAL IMAGE RETRIEVAL PLATFORM
        </div>

        <div class="hero-title">
            Chest X-Ray Image Retrieval
        </div>

        <div class="hero-description">
            Discover visually similar chest X-ray images
            using deep learning feature extraction and
            cosine similarity.
        </div>

        <div class="hero-tag">
            CNN &nbsp; · &nbsp; MobileNetV2 &nbsp; · &nbsp; DenseNet121
        </div>

        <div class="hero-decoration">✚</div>
    </div>
</body>
</html>
""", height=245, scrolling=False)


# =========================================================
# 13. STATISTICS
# =========================================================

st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

stat1, stat2, stat3 = st.columns(3)

with stat1:

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-label">GALLERY IMAGES</div>
        <div class="stat-value">{GALLERY_TOTAL:,}</div>
        <div class="stat-note">Available X-ray images</div>
    </div>
    """, unsafe_allow_html=True)

with stat2:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-label">IMAGE CATEGORIES</div>
        <div class="stat-value">02</div>
        <div class="stat-note">NORMAL and PNEUMONIA</div>
    </div>
    """, unsafe_allow_html=True)

with stat3:

    st.markdown("""
    <div class="stat-card">
        <div class="stat-label">FEATURE EXTRACTORS</div>
        <div class="stat-value">03</div>
        <div class="stat-note">Deep learning models</div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 14. RETRIEVAL SETTINGS
# =========================================================

st.markdown(
    '<div class="section-heading">Image Retrieval</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Choose the feature extractor and the number of similar images to retrieve.'
    '</div>',
    unsafe_allow_html=True
)

settings_col1, settings_col2, settings_col3 = st.columns(
    [1.2, 1, 1.2],
    gap="medium"
)

with settings_col1:

    selected_model = st.selectbox(
        "Feature Extractor",
        ["CNN", "MobileNetV2", "DenseNet121"],
        index=0,
        key="selected_model"
    )

with settings_col2:

    top_k = st.selectbox(
        "Number of Results",
        [5, 10],
        index=0,
        key="selected_top_k"
    )

with settings_col3:

    st.markdown("""
    <div style="
        background:#FFFFFF;
        border:1px solid #EEE6E8;
        border-radius:10px;
        padding:10px 13px;
        margin-top:27px;
        min-height:43px;">
        <div style="
            color:#9A858C;
            font-size:9px;
            font-weight:800;
            letter-spacing:1px;">
            SIMILARITY METHOD
        </div>
        <div style="
            color:#761F36;
            font-size:13px;
            font-weight:800;
            margin-top:3px;">
            Cosine Similarity
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 15. UPLOAD IMAGE AND PREVIEW
# =========================================================

st.markdown(
    '<div class="section-heading">Upload X-Ray Image</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">'
    'Upload a chest X-ray image as the query image for retrieval.'
    '</div>',
    unsafe_allow_html=True
)

upload_col, preview_col = st.columns(
    [1, 1],
    gap="large"
)

uploaded_file = None
uploaded_image = None

with upload_col:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Upload Image</div>
        <div class="panel-description">
            Select an X-ray image from your device.
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
        key="xray_uploader"
    )

    if uploaded_file is not None:

        try:

            uploaded_image = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.success("Image uploaded successfully.")

        except Exception:

            st.error("The uploaded file could not be opened.")
            uploaded_image = None


with preview_col:

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Image Preview</div>
        <div class="panel-description">
            Preview of the selected chest X-ray image.
        </div>
    </div>
    """, unsafe_allow_html=True)

    if uploaded_image is not None:

        # Thumbnail hanya untuk tampilan preview.
        # Gambar asli tetap digunakan untuk proses retrieval.
        preview_image = uploaded_image.copy()
        preview_image.thumbnail((320, 320))

        image_left, image_center, image_right = st.columns(
            [1, 3, 1]
        )

        with image_center:

            st.image(
                preview_image,
                caption=uploaded_file.name,
                width=300
            )

    else:

        st.markdown("""
        <div style="
            background:#FCFAFA;
            border:1.5px dashed #E2D3D8;
            border-radius:13px;
            min-height:180px;
            display:flex;
            align-items:center;
            justify-content:center;
            text-align:center;
            padding:20px;">
            <div>
                <div style="
                    color:#761F36;
                    font-size:14px;
                    font-weight:750;">
                    No image selected
                </div>
                <div style="
                    color:#A3979B;
                    font-size:11px;
                    margin-top:7px;">
                    Your uploaded image preview will appear here.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 16. FIND SIMILARITY BUTTON
# =========================================================

st.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)

run_button = st.button(
    "⌕   Find Similar X-Ray Images",
    type="primary",
    use_container_width=True,
    disabled=uploaded_image is None
)

if uploaded_image is None:

    st.caption(
        "Upload an X-ray image first to start the retrieval process."
    )


# =========================================================
# 17. SESSION STATE AND RETRIEVAL
# =========================================================

if "retrieval_results" not in st.session_state:
    st.session_state["retrieval_results"] = None

if "retrieval_signature" not in st.session_state:
    st.session_state["retrieval_signature"] = None

if "retrieval_time" not in st.session_state:
    st.session_state["retrieval_time"] = None


current_signature = None

if uploaded_file is not None and uploaded_image is not None:

    image_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    current_signature = (
        image_hash,
        selected_model,
        top_k
    )


if run_button and uploaded_image is not None:

    try:

        start_time = time.time()

        with st.spinner(
            f"Searching similar images using {selected_model}..."
        ):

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
            f"Retrieval completed successfully in {elapsed_time:.2f} seconds."
        )

    except Exception as error:

        st.error(
            f"An error occurred during retrieval: {error}"
        )


# =========================================================
# 18. DISPLAY RETRIEVAL RESULTS
# =========================================================

if (
    st.session_state["retrieval_results"] is not None
    and current_signature is not None
    and st.session_state["retrieval_signature"] == current_signature
):

    results = st.session_state["retrieval_results"]

    retrieval_time = st.session_state["retrieval_time"]

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">Retrieval Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'The most visually similar images retrieved from the gallery.'
        '</div>',
        unsafe_allow_html=True
    )

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">RETRIEVED IMAGES</div>
            <div class="stat-value">{len(results)}</div>
            <div class="stat-note">Top-K results</div>
        </div>
        """, unsafe_allow_html=True)

    with metric2:

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">FEATURE EXTRACTOR</div>
            <div class="stat-value" style="font-size:20px;">
                {html.escape(selected_model)}
            </div>
            <div class="stat-note">Selected model</div>
        </div>
        """, unsafe_allow_html=True)

    with metric3:

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">PROCESSING TIME</div>
            <div class="stat-value">{retrieval_time:.2f}s</div>
            <div class="stat-note">Retrieval execution time</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div style="height:15px"></div>',
        unsafe_allow_html=True
    )

    # Display results in rows of five cards.
    for row_start in range(0, len(results), 5):

        row_results = results[row_start:row_start + 5]

        result_columns = st.columns(5, gap="medium")

        for col, result in zip(result_columns, row_results):

            with col:

                label = str(result["Label"]).upper()
                filename = str(result["Filename"])

                try:

                    gallery_image = load_gallery_image(
                        label,
                        filename
                    )

                    st.image(
                        gallery_image,
                        use_container_width=True
                    )

                except Exception:

                    st.warning(
                        "Image preview unavailable."
                    )

                if label == "NORMAL":

                    label_class = "label-normal"

                else:

                    label_class = "label-pneumonia"

                st.markdown(f"""
                <div class="result-card">

                    <div class="result-rank">
                        RESULT #{result["Rank"]}
                    </div>

                    <span class="result-label {label_class}">
                        {html.escape(label)}
                    </span>

                    <div class="result-similarity">
                        {result["Similarity"] * 100:.2f}%
                    </div>

                    <div class="result-filename">
                        {html.escape(filename)}
                    </div>

                </div>
                """, unsafe_allow_html=True)

    # Results table
    st.markdown(
        '<div class="section-heading">Retrieval Summary</div>',
        unsafe_allow_html=True
    )

    results_df = pd.DataFrame(results)

    results_df["Similarity"] = (
        results_df["Similarity"] * 100
    ).round(2)

    results_df = results_df.rename(
        columns={
            "Similarity": "Similarity (%)"
        }
    )

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    # CSV download
    csv_data = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="↓  Download Retrieval Results (CSV)",
        data=csv_data,
        file_name="radial_retrieval_results.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.markdown("""
    <div class="info-box">
        <strong>Important note:</strong>
        Similarity scores represent the visual similarity
        between the uploaded image and gallery images based
        on extracted features. They do not represent a
        medical diagnosis or disease probability.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 19. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    RADIAL · RADIOLOGY IMAGE ANALYSIS PLATFORM
    <br>
    Chest X-Ray Image Retrieval Using Deep Learning
</div>
""", unsafe_allow_html=True)
