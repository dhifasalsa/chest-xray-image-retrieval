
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
# 2. THEME AND CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #153B43;
    --teal: #367D78;
    --sage: #DCE8E2;
    --paper: #F3F5F4;
    --white: #FFFFFF;
    --text: #263633;
    --muted: #71817C;
    --coral: #D98268;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}

.stApp {
    background: var(--paper);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1320px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--ink);
    border-right: none;
}

section[data-testid="stSidebar"] * {
    color: #F4F7F5 !important;
}

section[data-testid="stSidebar"] label {
    font-weight: 500;
}

section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #214C52;
    border: 1px solid #42666A;
    border-radius: 10px;
}

/* Headings */
h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.6px;
}

h1 {
    font-weight: 800 !important;
}

h2, h3 {
    font-weight: 700 !important;
}

/* Buttons */
.stButton > button {
    background: var(--ink);
    color: white;
    border: 1px solid var(--ink);
    border-radius: 10px;
    padding: 0.65rem 1.3rem;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: var(--teal);
    border-color: var(--teal);
    color: white;
    transform: translateY(-1px);
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #A8BDB4;
    border-radius: 14px;
    padding: 12px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EAE6;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 3px 12px rgba(21, 59, 67, 0.035);
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-size: 0.78rem;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: var(--ink);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

/* Images */
[data-testid="stImage"] img {
    border-radius: 12px;
}

/* Expanders */
[data-testid="stExpander"] {
    background: white;
    border: 1px solid #E4EAE6;
    border-radius: 12px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E4EAE6;
    border-radius: 12px;
    overflow: hidden;
}

/* Divider */
hr {
    border-color: #DCE4DF;
}

/* Footer */
.custom-footer {
    text-align: center;
    color: #81908A;
    font-size: 0.78rem;
    padding: 28px 0 10px;
    border-top: 1px solid #DCE4DF;
    margin-top: 35px;
}

/* Hero */
.hero {
    background: #FFFFFF;
    border: 1px solid #E4EAE6;
    border-radius: 18px;
    padding: 30px 32px;
    margin-bottom: 24px;
    box-shadow: 0 4px 18px rgba(21, 59, 67, 0.035);
}

.hero-eyebrow {
    color: #367D78;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

.hero-title {
    color: #153B43;
    font-family: 'Manrope', sans-serif;
    font-size: 34px;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -1.2px;
}

.hero-description {
    color: #71817C;
    font-size: 14px;
    line-height: 1.7;
    margin-top: 12px;
    max-width: 650px;
}

.section-label {
    color: #367D78;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.6px;
    margin-bottom: 5px;
}

.result-card {
    background: white;
    border: 1px solid #E4EAE6;
    border-radius: 14px;
    padding: 13px;
    margin-bottom: 10px;
}

.result-rank {
    color: #367D78;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-name {
    color: #153B43;
    font-weight: 700;
    font-size: 15px;
}

.small-muted {
    color: #71817C;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HUGGING FACE CONFIGURATION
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

IMAGE_SIZE = (224, 224)


# =========================================================
# 4. LOAD MODEL AND DATA
# =========================================================

@st.cache_resource(show_spinner="Loading feature extraction model...")
def load_model(model_name):

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=MODEL_FILES[model_name]
    )

    model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    return model


@st.cache_data(show_spinner="Loading image embeddings...")
def load_embeddings(model_name):

    embedding_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=EMBEDDING_FILES[model_name]
    )

    data = np.load(embedding_path)

    query_embeddings = data["query"].astype("float32")
    gallery_embeddings = data["gallery"].astype("float32")

    return query_embeddings, gallery_embeddings


@st.cache_data(show_spinner="Loading gallery index...")
def load_gallery_index():

    index_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=GALLERY_INDEX_FILE
    )

    index_df = pd.read_csv(index_path)

    return index_df


@st.cache_data(show_spinner="Loading gallery image...")
def load_gallery_image(label, filename):

    image_path = f"gallery/{label}/{filename}"

    downloaded_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=image_path
    )

    image = Image.open(downloaded_path).convert("RGB")

    return image


# =========================================================
# 5. IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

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

    # CNN memiliki Rescaling layer di dalam model.
    # Karena itu, tidak perlu melakukan rescaling manual.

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
    ).reshape(1, -1)

    return feature


# =========================================================
# 7. IMAGE RETRIEVAL
# =========================================================

def perform_retrieval(
    uploaded_image,
    model_name,
    top_k
):

    model = load_model(model_name)

    query_embeddings, gallery_embeddings = load_embeddings(
        model_name
    )

    gallery_index = load_gallery_index()

    if len(gallery_embeddings) != len(gallery_index):
        raise ValueError(
            "Jumlah gallery embeddings tidak sama dengan jumlah gallery index."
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

    for rank, index in enumerate(top_indices, start=1):

        row = gallery_index.iloc[index]

        relative_path = str(row["relative_path"])
        filename = relative_path.split("/")[-1]
        label = str(row["label"])

        results.append({
            "rank": rank,
            "index": int(index),
            "filename": filename,
            "label": label,
            "similarity": float(similarities[index])
        })

    return results


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 12px 0 25px 0;">
        <div style="font-size: 23px; font-weight: 800;
                    font-family: Manrope, sans-serif;
                    letter-spacing: 1px;">
            RADIAL
        </div>
        <div style="font-size: 10px; letter-spacing: 2px;
                    color: #AFC7BF;">
            IMAGING INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        "### Retrieval Settings"
    )

    model_name = st.selectbox(
        "Feature Extraction Model",
        [
            "CNN",
            "MobileNetV2",
            "DenseNet121"
        ],
        index=0
    )

    top_k = st.selectbox(
        "Number of Results",
        [3, 5, 10],
        index=1
    )

    st.markdown("---")

    st.markdown(
        "### Gallery Information"
    )

    st.markdown("""
    <div style="
        background: #214C52;
        padding: 15px;
        border-radius: 12px;
        margin-bottom: 10px;
    ">
        <div style="font-size: 11px; color: #B8D0C8;">
            TOTAL GALLERY IMAGES
        </div>
        <div style="font-size: 27px; font-weight: 800;
                    color: white; margin-top: 4px;">
            5,217
        </div>
    </div>
    <div style="
        background: #214C52;
        padding: 15px;
        border-radius: 12px;
    ">
        <div style="font-size: 11px; color: #B8D0C8;">
            IMAGE CATEGORIES
        </div>
        <div style="font-size: 15px; font-weight: 600;
                    color: white; margin-top: 7px;">
            NORMAL
        </div>
        <div style="font-size: 15px; font-weight: 600;
                    color: white; margin-top: 5px;">
            PNEUMONIA
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <div style="font-size: 11px; color: #B8C9C2; line-height: 1.7;">
        <b>ABOUT THIS SYSTEM</b><br>
        A research-based image retrieval application
        using deep learning feature extraction and
        cosine similarity.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. MAIN HEADER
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
        Discover visually similar chest X-ray images
        through deep learning-based feature extraction.
        Compare image representations and retrieve
        the most relevant images from the reference gallery.
    </div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# 10. OVERVIEW METRICS
# =========================================================

st.markdown(
    '<div class="section-label">SYSTEM OVERVIEW</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric(
        label="Available Models",
        value="03",
        delta="Deep Learning"
    )

with metric2:
    st.metric(
        label="Gallery Images",
        value="5,217",
        delta="Reference Dataset"
    )

with metric3:
    st.metric(
        label="Image Categories",
        value="02",
        delta="NORMAL / PNEUMONIA"
    )


st.markdown("")
st.markdown("---")


# =========================================================
# 11. UPLOAD AND QUERY SECTION
# =========================================================

st.markdown(
    '<div class="section-label">IMAGE RETRIEVAL</div>',
    unsafe_allow_html=True
)

st.subheader("Analyze Chest X-Ray Image")

st.write(
    "Upload a chest X-ray image to find visually similar "
    "images from the reference gallery."
)

left_col, right_col = st.columns(
    [1.15, 0.85],
    gap="large"
)

with left_col:

    uploaded_file = st.file_uploader(
        "Upload Chest X-Ray",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, and PNG."
    )

    st.caption(
        "Recommended image format: JPG or PNG."
    )

with right_col:

    st.markdown("""
    <div style="
        background: white;
        border: 1px solid #E4EAE6;
        border-radius: 13px;
        padding: 18px;
        height: 100%;
    ">
        <div style="
            color: #367D78;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1px;
            margin-bottom: 10px;
        ">
            CURRENT CONFIGURATION
        </div>
        <div style="color: #153B43; font-weight: 700;">
            Feature Extraction
        </div>
        <div style="color: #71817C; font-size: 13px; margin-bottom: 12px;">
            Selected model is used to represent the uploaded image.
        </div>
        <div style="color: #153B43; font-weight: 700;">
            Similarity Measurement
        </div>
        <div style="color: #71817C; font-size: 13px;">
            Cosine similarity ranks images based on feature similarity.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 12. QUERY PREVIEW AND RETRIEVAL BUTTON
# =========================================================

if uploaded_file is not None:

    uploaded_image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.markdown("")
    preview_col, action_col = st.columns(
        [1, 1.3],
        gap="large"
    )

    with preview_col:

        st.markdown("**Uploaded Image**")

        st.image(
            uploaded_image,
            use_container_width=True
        )

    with action_col:

        st.markdown("**Ready for Analysis**")

        st.markdown("""
        <div style="
            background: white;
            border: 1px solid #E4EAE6;
            border-radius: 13px;
            padding: 20px;
            margin-bottom: 15px;
        ">
            <div style="color: #71817C; font-size: 12px;">
                SELECTED MODEL
            </div>
            <div style="
                color: #153B43;
                font-size: 20px;
                font-weight: 800;
                margin: 5px 0 14px 0;
            ">
                """ + model_name + """
            </div>
            <div style="color: #71817C; font-size: 12px;">
                RETRIEVAL METHOD
            </div>
            <div style="
                color: #153B43;
                font-size: 15px;
                font-weight: 700;
                margin-top: 5px;
            ">
                Cosine Similarity
            </div>
        </div>
        """, unsafe_allow_html=True)

        run_retrieval = st.button(
            "Find Similar Images",
            use_container_width=True
        )

    # Unique identity of uploaded image and configuration
    file_bytes = uploaded_file.getvalue()

    current_signature = hashlib.md5(
        file_bytes + model_name.encode() + str(top_k).encode()
    ).hexdigest()

    if run_retrieval:

        try:

            start_time = time.time()

            with st.spinner(
                "Analyzing image and searching the gallery..."
            ):

                results = perform_retrieval(
                    uploaded_image,
                    model_name,
                    top_k
                )

            elapsed_time = time.time() - start_time

            st.session_state["retrieval_results"] = results
            st.session_state["retrieval_time"] = elapsed_time
            st.session_state["retrieval_signature"] = current_signature

            st.success(
                "Image retrieval completed successfully."
            )

        except Exception as error:

            st.error(
                f"Retrieval failed: {error}"
            )

    # =====================================================
    # 13. DISPLAY RETRIEVAL RESULTS
    # =====================================================

    if (
        st.session_state.get("retrieval_signature")
        == current_signature
    ):

        results = st.session_state["retrieval_results"]
        elapsed_time = st.session_state["retrieval_time"]

        st.markdown("---")

        st.markdown(
            '<div class="section-label">RETRIEVAL OUTPUT</div>',
            unsafe_allow_html=True
        )

        st.subheader("Most Similar Images")

        result_metric1, result_metric2, result_metric3 = st.columns(3)

        with result_metric1:
            st.metric(
                "Retrieved Images",
                len(results)
            )

        with result_metric2:
            st.metric(
                "Processing Time",
                f"{elapsed_time:.2f} sec"
            )

        with result_metric3:
            st.metric(
                "Selected Model",
                model_name
            )

        st.markdown("")

        # Display result cards
        result_columns = st.columns(
            min(3, len(results)),
            gap="medium"
        )

        for i, result in enumerate(results):

            with result_columns[i % len(result_columns)]:

                gallery_image = load_gallery_image(
                    result["label"],
                    result["filename"]
                )

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-rank">
                            RESULT {result["rank"]:02d}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.image(
                    gallery_image,
                    use_container_width=True
                )

                st.markdown(
                    f"""
                    <div style="
                        color: #153B43;
                        font-size: 15px;
                        font-weight: 700;
                        margin-top: 8px;
                    ">
                        {result["label"]}
                    </div>
                    <div style="
                        color: #71817C;
                        font-size: 11px;
                        margin-top: 3px;
                        word-break: break-word;
                    ">
                        {result["filename"]}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                similarity_percent = result["similarity"] * 100

                st.markdown(
                    f"""
                    <div style="
                        color: #367D78;
                        font-size: 12px;
                        font-weight: 700;
                        margin-top: 12px;
                    ">
                        Similarity Score
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.progress(
                    float(
                        np.clip(
                            result["similarity"],
                            0,
                            1
                        )
                    )
                )

                st.markdown(
                    f"""
                    <div style="
                        color: #153B43;
                        font-size: 18px;
                        font-weight: 800;
                    ">
                        {similarity_percent:.2f}%
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        # =================================================
        # 14. RESULT SUMMARY TABLE
        # =================================================

        st.markdown("---")

        st.subheader("Retrieval Summary")

        summary_data = []

        for result in results:

            summary_data.append({
                "Rank": result["rank"],
                "Image Name": result["filename"],
                "Category": result["label"],
                "Similarity (%)": round(
                    result["similarity"] * 100,
                    2
                )
            })

        summary_df = pd.DataFrame(
            summary_data
        )

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

else:

    st.markdown("""
    <div style="
        background: white;
        border: 1px solid #E4EAE6;
        border-radius: 14px;
        padding: 28px;
        text-align: center;
        margin-top: 20px;
    ">
        <div style="
            color: #367D78;
            font-size: 28px;
            margin-bottom: 10px;
        ">
            ◉
        </div>
        <div style="
            color: #153B43;
            font-size: 17px;
            font-weight: 700;
        ">
            Ready for Image Retrieval
        </div>
        <div style="
            color: #71817C;
            font-size: 13px;
            margin-top: 7px;
        ">
            Upload a chest X-ray image to begin the analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 15. MEDICAL DISCLAIMER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="
    background: #E8EFEB;
    border-left: 4px solid #367D78;
    border-radius: 8px;
    padding: 15px 18px;
    margin-top: 15px;
">
    <div style="
        color: #153B43;
        font-weight: 700;
        font-size: 13px;
        margin-bottom: 5px;
    ">
        Research Disclaimer
    </div>
    <div style="
        color: #536963;
        font-size: 12px;
        line-height: 1.7;
    ">
        This application is developed for academic research
        and image retrieval experiments. Similarity scores
        represent feature similarity, not diagnostic confidence.
        This system is not intended to replace professional
        medical evaluation or clinical diagnosis.
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 16. FOOTER
# =========================================================

st.markdown("""
<div class="custom-footer">
    <b style="color: #153B43;">RADIAL</b>
    &nbsp; | &nbsp;
    Chest X-Ray Image Retrieval
    <br>
    Academic Deep Learning Research Project
</div>
""", unsafe_allow_html=True)
