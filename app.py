
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib
import time
import html

from io import BytesIO
from PIL import Image, ImageOps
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

/* SIDEBAR */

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

/* BUTTON */

.stButton > button {
    background: #761F36 !important;
    color: #FFFFFF !important;
    border: 1px solid #761F36 !important;
    border-radius: 10px;
    padding: 12px 20px;
    min-height: 48px;
    font-weight: 750;
}

.stButton > button p,
.stButton > button span,
.stButton > button div {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background: #5E162A !important;
    color: #FFFFFF !important;
    border-color: #5E162A !important;
}

.stButton > button:hover p,
.stButton > button:hover span {
    color: #FFFFFF !important;
}

.stButton > button:disabled {
    background: #C9B8BD !important;
    color: #FFFFFF !important;
    border-color: #C9B8BD !important;
    opacity: 1 !important;
}

/* SELECTBOX */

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

/* UPLOADER */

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

/* RESULT IMAGE */

[data-testid="stImage"] img {
    object-fit: contain;
}

/* STATISTICS */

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

/* SECTION */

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

/* INFO */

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

/* FOOTER */

.footer {
    border-top: 1px solid #EAE1E3;
    margin-top: 40px;
    padding-top: 18px;
    text-align: center;
    color: #A3979B;
    font-size: 10px;
    letter-spacing: .4px;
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

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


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

    return Image.open(image_path).convert("RGB")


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

    return np.asarray(
        feature,
        dtype=np.float32
    ).reshape(1, -1)


# =========================================================
# 10. IMAGE RETRIEVAL
# =========================================================

def perform_retrieval(image, model_name, top_k, similarity_method):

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

    # COSINE SIMILARITY
    if similarity_method == "Cosine Similarity":

        scores = cosine_similarity(
            query_feature,
            gallery_embeddings
        )[0]

        # Higher score = more similar
        ranked_indices = np.argsort(scores)[::-1][:top_k]

        score_name = "Similarity"

    # EUCLIDEAN DISTANCE
    elif similarity_method == "Euclidean Distance":

        scores = np.linalg.norm(
            gallery_embeddings - query_feature,
            axis=1
        )

        # Lower distance = more similar
        ranked_indices = np.argsort(scores)[:top_k]

        score_name = "Distance"

    else:

        raise ValueError("Similarity method tidak dikenali.")

    results = []

    for rank, idx in enumerate(ranked_indices, start=1):

        row = gallery_index.iloc[idx]

        filename = str(
            row["relative_path"]
        ).replace("\\", "/").split("/")[-1]

        label = str(row["label"]).upper()

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": label,
            score_name: float(scores[idx])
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
            similarity measurement.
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

st.markdown(
    '<div style="height:12px"></div>',
    unsafe_allow_html=True
)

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
    'Choose the feature extractor, similarity method, and number of results.'
    '</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    settings_col1, settings_col2, settings_col3 = st.columns(
        [1.2, 1.2, 1],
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

        similarity_method = st.selectbox(
            "Similarity Method",
            ["Cosine Similarity", "Euclidean Distance"],
            index=0,
            key="similarity_method"
        )

    with settings_col3:

        top_k = st.selectbox(
            "Number of Results",
            [5, 10],
            index=0,
            key="selected_top_k"
        )

    st.divider()

    st.markdown(
        f"**Current Configuration:** {selected_model} · "
        f"{similarity_method} · Top-{top_k} Results"
    )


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

    with st.container(border=True):

        st.markdown("**Upload Image**")

        st.caption(
            "Select an X-ray image from your device."
        )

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

                st.error(
                    "The uploaded file could not be opened."
                )

                uploaded_image = None


with preview_col:

    with st.container(border=True):

        st.markdown("**Image Preview**")

        st.caption(
            "Preview of the selected chest X-ray image."
        )

        if uploaded_image is not None:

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
                border:1px dashed #D9BEC6;
                border-radius:10px;
                min-height:150px;
                display:flex;
                align-items:center;
                justify-content:center;
                text-align:center;
                padding:20px;">
                <div>
                    <div style="
                        color:#761F36;
                        font-size:13px;
                        font-weight:700;">
                        No image selected
                    </div>
                    <div style="
                        color:#A3979B;
                        font-size:11px;
                        margin-top:6px;">
                        Uploaded image preview will appear here.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 16. FIND SIMILARITY BUTTON
# =========================================================

st.markdown(
    '<div style="height:12px"></div>',
    unsafe_allow_html=True
)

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
        top_k,
        similarity_method
    )


if run_button and uploaded_image is not None:

    try:

        start_time = time.time()

        with st.spinner(
            f"Searching similar images using {selected_model} "
            f"and {similarity_method}..."
        ):

            retrieval_results = perform_retrieval(
                uploaded_image,
                selected_model,
                top_k,
                similarity_method
            )

        elapsed_time = time.time() - start_time

        st.session_state["retrieval_results"] = retrieval_results

        st.session_state["retrieval_signature"] = current_signature

        st.session_state["retrieval_time"] = elapsed_time

        st.success(
            f"Retrieval completed successfully in {elapsed_time:.2f} seconds."
        )

    except Exception as error:

        st.session_state["retrieval_results"] = None
        st.session_state["retrieval_signature"] = None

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

    score_column = (
        "Similarity"
        if similarity_method == "Cosine Similarity"
        else "Distance"
    )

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

    # RESULT CARDS: FIVE IMAGES PER ROW

    for row_start in range(0, len(results), 5):

        row_results = results[row_start:row_start + 5]

        result_columns = st.columns(5, gap="medium")

        for col, result in zip(result_columns, row_results):

            with col:

                label = str(result["Label"]).upper()
                filename = str(result["Filename"])

                with st.container(border=True):

                    st.caption(
                        f"RESULT #{result['Rank']}"
                    )

                    try:

                        gallery_image = load_gallery_image(
                            label,
                            filename
                        )

                        # Make all result images square without cropping.
                        display_image = ImageOps.contain(
                            gallery_image,
                            (300, 300)
                        )

                        square_image = Image.new(
                            "RGB",
                            (300, 300),
                            (245, 242, 241)
                        )

                        x_position = (
                            300 - display_image.width
                        ) // 2

                        y_position = (
                            300 - display_image.height
                        ) // 2

                        square_image.paste(
                            display_image,
                            (x_position, y_position)
                        )

                        st.image(
                            square_image,
                            use_container_width=True
                        )

                    except Exception:

                        st.warning(
                            "Image preview unavailable."
                        )

                    # CLASS LABEL

                    if label == "NORMAL":

                        st.success("NORMAL")

                    elif label == "PNEUMONIA":

                        st.warning("PNEUMONIA")

                    else:

                        st.info(label)

                    # SIMILARITY OR DISTANCE SCORE

                    if score_column == "Similarity":

                        score_text = (
                            f"{result[score_column] * 100:.2f}%"
                        )

                        score_label = "Similarity"

                    else:

                        score_text = (
                            f"{result[score_column]:.4f}"
                        )

                        score_label = "Euclidean Distance"

                    st.markdown(
                        f"**{score_label}: {score_text}**"
                    )

                    # IMAGE FILENAME

                    st.caption(filename)


    # =====================================================
    # RETRIEVAL SUMMARY
    # =====================================================

    st.markdown(
        '<div class="section-heading">Retrieval Summary</div>',
        unsafe_allow_html=True
    )

    results_df = pd.DataFrame(results)

    if score_column == "Similarity":

        results_df["Similarity (%)"] = (
            results_df["Similarity"] * 100
        ).round(2)

        results_df = results_df.drop(
            columns=["Similarity"]
        )

    else:

        results_df["Euclidean Distance"] = (
            results_df["Distance"]
        ).round(4)

        results_df = results_df.drop(
            columns=["Distance"]
        )

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )


    # =====================================================
    # CSV DOWNLOAD
    # =====================================================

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


    # =====================================================
    # DISCLAIMER
    # =====================================================

    if similarity_method == "Cosine Similarity":

        method_explanation = (
            "Higher cosine similarity values indicate "
            "greater feature similarity."
        )

    else:

        method_explanation = (
            "Lower Euclidean distance values indicate "
            "greater feature similarity."
        )

    st.markdown(f"""
    <div class="info-box">
        <strong>Important note:</strong>
        {method_explanation}
        These measurements represent visual feature similarity
        between images. They do not represent a medical diagnosis
        or disease probability.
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
