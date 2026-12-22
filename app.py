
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
# 1. PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="RADIAL | Chest X-Ray Retrieval",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 2. DESIGN SYSTEM
# =====================================================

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
}

.stApp {
    background: var(--paper);
    font-family: 'DM Sans', sans-serif;
    color: var(--text);
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.5px;
}

h1 {
    font-weight: 800 !important;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* Header */
.brand {
    color: var(--ink);
    font-family: 'Manrope', sans-serif;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 1px;
}

.brand-sub {
    color: var(--muted);
    font-size: 9px;
    letter-spacing: 2px;
    font-weight: 600;
}

.hero-title {
    color: var(--ink);
    font-family: 'Manrope', sans-serif;
    font-size: 37px;
    font-weight: 800;
    line-height: 1.2;
    letter-spacing: -1.3px;
}

.hero-desc {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
    max-width: 650px;
}

.eyebrow {
    color: var(--teal);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 12px;
}

/* Panels */
.panel {
    background: white;
    border: 1px solid #E4EAE6;
    border-radius: 15px;
    padding: 23px;
}

.step-number {
    background: #E6F0EB;
    color: #367D78;
    width: 27px;
    height: 27px;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 12px;
    margin-right: 8px;
}

.step-heading {
    color: #153B43;
    font-size: 16px;
    font-weight: 700;
}

.helper-text {
    color: #71817C;
    font-size: 12px;
    line-height: 1.6;
}

/* Upload */
[data-testid="stFileUploader"] {
    background: #F7F9F7;
    border: 1px dashed #A8BDB4;
    border-radius: 12px;
    padding: 10px;
}

/* Buttons */
.stButton > button {
    background: #153B43;
    color: white;
    border: 1px solid #153B43;
    border-radius: 10px;
    min-height: 46px;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #367D78;
    border-color: #367D78;
    color: white;
}

/* Inputs */
[data-baseweb="select"] > div {
    border-radius: 9px;
    border-color: #DCE4DF;
    background: white;
}

[data-testid="stImage"] img {
    border-radius: 11px;
}

/* Result */
.result-panel {
    background: white;
    border: 1px solid #E4EAE6;
    border-radius: 13px;
    padding: 13px;
}

.result-number {
    color: #367D78;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-label {
    color: #153B43;
    font-size: 15px;
    font-weight: 700;
}

.result-file {
    color: #71817C;
    font-size: 11px;
    overflow-wrap: anywhere;
}

.score-label {
    color: #367D78;
    font-size: 11px;
    font-weight: 700;
}

/* Metric */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E4EAE6;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: #153B43;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

hr {
    border-color: #DCE4DF;
}

.footer {
    text-align: center;
    color: #81908A;
    font-size: 11px;
    padding-top: 25px;
    margin-top: 35px;
    border-top: 1px solid #DCE4DF;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HUGGING FACE CONFIGURATION
# =====================================================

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


# =====================================================
# 4. LOAD RESOURCES
# =====================================================

@st.cache_resource(show_spinner="Loading model...")
def load_model(model_name):

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=MODEL_FILES[model_name]
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


@st.cache_data(show_spinner="Loading embeddings...")
def load_embeddings(model_name):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=EMBEDDING_FILES[model_name]
    )

    data = np.load(path)

    return (
        data["query"].astype("float32"),
        data["gallery"].astype("float32")
    )


@st.cache_data(show_spinner="Loading gallery index...")
def load_gallery_index():

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=GALLERY_INDEX_FILE
    )

    return pd.read_csv(path)


@st.cache_data(show_spinner="Loading retrieved image...")
def load_gallery_image(label, filename):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        repo_type=HF_REPO_TYPE,
        filename=f"gallery/{label}/{filename}"
    )

    return Image.open(path).convert("RGB")


# =====================================================
# 5. PREPROCESSING
# =====================================================

def preprocess_image(image, model_name):

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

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

    return array


# =====================================================
# 6. FEATURE EXTRACTION
# =====================================================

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
# 7. RETRIEVAL
# =====================================================

def perform_retrieval(image, model_name, top_k):

    model = load_model(model_name)

    _, gallery_embeddings = load_embeddings(model_name)

    gallery_index = load_gallery_index()

    if len(gallery_embeddings) != len(gallery_index):
        raise ValueError(
            "Gallery index and embeddings have different lengths."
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

    for rank, index in enumerate(indices, start=1):

        row = gallery_index.iloc[index]

        filename = str(row["relative_path"]).split("/")[-1]

        results.append({
            "rank": rank,
            "filename": filename,
            "label": str(row["label"]),
            "similarity": float(scores[index])
        })

    return results


# =====================================================
# 8. HEADER
# =====================================================

header_left, header_right = st.columns(
    [1, 1],
    vertical_alignment="center"
)

with header_left:

    st.markdown("""
    <div class="brand">RADIAL</div>
    <div class="brand-sub">MEDICAL IMAGING RETRIEVAL</div>
    """, unsafe_allow_html=True)

with header_right:

    st.markdown(
        "<div style='text-align:right;color:#71817C;"
        "font-size:12px;'>DEEP LEARNING RESEARCH</div>",
        unsafe_allow_html=True
    )

st.markdown("")
st.markdown("---")

st.markdown("""
<div class="eyebrow">CHEST X-RAY IMAGE ANALYSIS</div>

<div class="hero-title">
    Find Similar<br>Chest X-Ray Images
</div>

<div class="hero-desc">
    Upload a chest X-ray image and discover visually
    similar images from the reference gallery using
    deep learning feature extraction.
</div>
""", unsafe_allow_html=True)

st.markdown("")
st.markdown("---")


# =====================================================
# 9. STEP 1 - UPLOAD IMAGE
# =====================================================

st.markdown("""
<div>
    <span class="step-number">01</span>
    <span class="step-heading">Upload your image</span>
</div>
<div class="helper-text" style="margin:7px 0 15px 35px;">
    Select a chest X-ray image from your device.
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an X-Ray image",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed"
)

uploaded_image = None

if uploaded_file is not None:

    uploaded_image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.markdown("**Image preview**")

    preview_col, info_col = st.columns(
        [1, 2],
        vertical_alignment="center"
    )

    with preview_col:

        st.image(
            uploaded_image,
            use_container_width=True
        )

    with info_col:

        st.markdown(
            f"**{uploaded_file.name}**"
        )

        st.caption(
            f"Image dimensions: {uploaded_image.width} × {uploaded_image.height} pixels"
        )

        st.caption(
            "Your image is ready to be processed."
        )


st.markdown("")
st.markdown("---")


# =====================================================
# 10. STEP 2 - RETRIEVAL SETTINGS
# =====================================================

st.markdown("""
<div>
    <span class="step-number">02</span>
    <span class="step-heading">Configure retrieval</span>
</div>
<div class="helper-text" style="margin:7px 0 15px 35px;">
    Select the feature extraction model and the number of images to retrieve.
</div>
""", unsafe_allow_html=True)

setting_col1, setting_col2 = st.columns(2)

with setting_col1:

    model_name = st.selectbox(
        "Feature extraction model",
        ["CNN", "MobileNetV2", "DenseNet121"]
    )

with setting_col2:

    top_k = st.selectbox(
        "Number of similar images",
        [3, 5, 10],
        index=1
    )

st.markdown(
    """
    <div class="helper-text">
        Similarity measurement: Cosine Similarity
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("")
st.markdown("---")


# =====================================================
# 11. STEP 3 - RUN RETRIEVAL
# =====================================================

st.markdown("""
<div>
    <span class="step-number">03</span>
    <span class="step-heading">Start image retrieval</span>
</div>
<div class="helper-text" style="margin:7px 0 15px 35px;">
    Click the button below to search for visually similar images.
</div>
""", unsafe_allow_html=True)

run_button = st.button(
    "Find Similar Images",
    use_container_width=True,
    disabled=uploaded_image is None
)


# =====================================================
# 12. EXECUTE RETRIEVAL
# =====================================================

if uploaded_file is not None:

    file_signature = hashlib.md5(
        uploaded_file.getvalue()
        + model_name.encode()
        + str(top_k).encode()
    ).hexdigest()

    if run_button:

        try:

            with st.spinner(
                "Processing image and searching the gallery..."
            ):

                start_time = time.time()

                results = perform_retrieval(
                    uploaded_image,
                    model_name,
                    top_k
                )

                elapsed_time = time.time() - start_time

            st.session_state["results"] = results
            st.session_state["elapsed"] = elapsed_time
            st.session_state["signature"] = file_signature

            st.success("Image retrieval completed.")

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )

    # =================================================
    # 13. DISPLAY RESULTS
    # =================================================

    if st.session_state.get("signature") == file_signature:

        results = st.session_state["results"]
        elapsed = st.session_state["elapsed"]

        st.markdown("")
        st.markdown("---")

        st.markdown("""
        <div>
            <span class="step-number">04</span>
            <span class="step-heading">Similar images</span>
        </div>
        <div class="helper-text" style="margin:7px 0 18px 35px;">
            Images are ranked from the highest to the lowest similarity score.
        </div>
        """, unsafe_allow_html=True)

        m1, m2 = st.columns(2)

        with m1:
            st.metric(
                "Retrieved images",
                len(results)
            )

        with m2:
            st.metric(
                "Processing time",
                f"{elapsed:.2f} seconds"
            )

        st.markdown("")

        columns = st.columns(
            min(3, len(results)),
            gap="medium"
        )

        for i, result in enumerate(results):

            with columns[i % len(columns)]:

                gallery_image = load_gallery_image(
                    result["label"],
                    result["filename"]
                )

                st.image(
                    gallery_image,
                    use_container_width=True
                )

                st.markdown(
                    f"""
                    <div class="result-number">
                        RESULT {result["rank"]:02d}
                    </div>
                    <div class="result-label">
                        {result["label"]}
                    </div>
                    <div class="result-file">
                        {result["filename"]}
                    </div>
                    <div class="score-label" style="margin-top:12px;">
                        SIMILARITY SCORE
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
                    f"**{result['similarity'] * 100:.2f}%**"
                )

        # Summary
        st.markdown("")
        st.markdown("---")

        with st.expander("View retrieval details"):

            summary = pd.DataFrame([
                {
                    "Rank": r["rank"],
                    "Image": r["filename"],
                    "Category": r["label"],
                    "Similarity (%)": round(
                        r["similarity"] * 100,
                        2
                    )
                }
                for r in results
            ])

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# 14. DISCLAIMER
# =====================================================

st.markdown("")
st.markdown("---")

st.markdown("""
<div style="
    background:#E8EFEB;
    border-left:4px solid #367D78;
    padding:15px 18px;
    border-radius:8px;
">
    <div style="
        color:#153B43;
        font-weight:700;
        font-size:13px;
        margin-bottom:5px;
    ">
        Research Disclaimer
    </div>
    <div style="
        color:#536963;
        font-size:12px;
        line-height:1.7;
    ">
        This application is intended for academic research
        and image retrieval experiments. Similarity scores
        indicate feature similarity, not diagnostic confidence.
        It should not be used as a substitute for professional
        medical evaluation or clinical diagnosis.
    </div>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 15. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    <b style="color:#153B43;">RADIAL</b>
    &nbsp; · &nbsp;
    Chest X-Ray Image Retrieval
    <br><br>
    Academic Research Project
</div>
""", unsafe_allow_html=True)
