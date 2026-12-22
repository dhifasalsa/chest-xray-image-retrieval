
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import time

from PIL import Image
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Chest X-Ray Image Retrieval",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CONFIGURATION
# =====================================================

HF_REPO = "dhifasalsa/chest-xray-retrieval-gallery"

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

MODEL_DESCRIPTIONS = {
    "CNN": "Custom Convolutional Neural Network",
    "MobileNetV2": "Lightweight CNN Architecture",
    "DenseNet121": "Dense Convolutional Network"
}

TOTAL_GALLERY = 5217
TOTAL_NORMAL = 1341
TOTAL_PNEUMONIA = 3876


# =====================================================
# 3. MEDICAL HOSPITAL THEME
# =====================================================

st.markdown("""
<style>

/* GENERAL */
.stApp {
    background-color: #EAF1F6;
    color: #173B57;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* TEXT */
h1, h2, h3, h4 {
    color: #173B57 !important;
}

p, label, li {
    color: #34495E;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #173B57 !important;
    margin-bottom: 5px;
}

.subtitle {
    color: #527086 !important;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #173B57 !important;
    font-size: 22px;
    font-weight: 750;
    margin-top: 15px;
    margin-bottom: 12px;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #DCE8F0;
}

[data-testid="stSidebar"] * {
    color: #173B57;
}

/* METRIC CARDS */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #D5E1E9;
    border-radius: 14px;
    padding: 20px;
    min-height: 120px;
    box-shadow: 0 2px 8px rgba(23, 59, 87, 0.05);
}

.metric-label {
    font-size: 13px;
    color: #60788B !important;
    margin-bottom: 8px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #176B87 !important;
}

.metric-note {
    font-size: 12px;
    color: #368477 !important;
    margin-top: 5px;
}

/* DISCLAIMER */
.disclaimer {
    background: #FFF8E8;
    border: 1px solid #EBD9A8;
    border-left: 4px solid #C99B38;
    border-radius: 7px;
    padding: 13px 16px;
    color: #72551A !important;
    font-size: 13px;
}

/* BUTTON */
div.stButton > button {
    background-color: #176B87;
    color: #FFFFFF !important;
    border: none;
    border-radius: 9px;
    padding: 0.65rem 1.2rem;
    font-weight: 650;
}

div.stButton > button:hover {
    background-color: #12546D;
    color: #FFFFFF !important;
}

/* INPUT */
.stSelectbox label,
.stFileUploader label {
    color: #173B57 !important;
    font-weight: 600;
}

[data-baseweb="select"] > div {
    background-color: #FFFFFF;
    color: #173B57;
    border-color: #B9CAD7;
}

[data-testid="stFileUploader"] {
    background-color: #FFFFFF;
    border-radius: 12px;
}

/* RESULT */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF;
    border-radius: 10px;
}

/* PROGRESS */
.stProgress > div > div > div {
    background-color: #238A88;
}

/* DIVIDER */
hr {
    border-color: #D5E1E9;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD MODEL
# =====================================================

@st.cache_resource
def load_model(model_name):

    model_path = hf_hub_download(
        repo_id=HF_REPO,
        filename=MODEL_FILES[model_name],
        repo_type="dataset"
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


# =====================================================
# 5. LOAD GALLERY EMBEDDINGS
# =====================================================

@st.cache_resource
def load_embeddings(model_name):

    embedding_path = hf_hub_download(
        repo_id=HF_REPO,
        filename=EMBEDDING_FILES[model_name],
        repo_type="dataset"
    )

    data = np.load(embedding_path)

    return data["gallery"].astype("float32")


# =====================================================
# 6. LOAD GALLERY INDEX
# =====================================================

@st.cache_data
def load_gallery_index():

    index_path = hf_hub_download(
        repo_id=HF_REPO,
        filename="deployment/gallery_index.csv",
        repo_type="dataset"
    )

    return pd.read_csv(index_path)


# =====================================================
# 7. LOAD GALLERY IMAGE
# =====================================================

@st.cache_data
def load_gallery_image(label, filename):

    image_path = f"gallery/{label}/{filename}"

    path = hf_hub_download(
        repo_id=HF_REPO,
        filename=image_path,
        repo_type="dataset"
    )

    with Image.open(path) as image:
        return image.convert("RGB").copy()


# =====================================================
# 8. QUERY IMAGE PREPROCESSING
# =====================================================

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

    return image_array


# =====================================================
# 9. FEATURE EXTRACTION
# =====================================================

def extract_feature(image, model_name):

    model = load_model(model_name)

    image_array = preprocess_image(
        image,
        model_name
    )

    feature = model.predict(
        image_array,
        verbose=0
    )

    return feature.astype("float32")


# =====================================================
# 10. RETRIEVAL PROCESS
# =====================================================

def perform_retrieval(
    query_image,
    model_name,
    top_k
):

    start_time = time.perf_counter()

    # Extract query feature
    query_embedding = extract_feature(
        query_image,
        model_name
    )

    # Load gallery embedding
    gallery_embeddings = load_embeddings(
        model_name
    )

    # Load gallery index
    gallery_index = load_gallery_index()

    # Verify gallery alignment
    if len(gallery_embeddings) != len(gallery_index):
        raise ValueError(
            "Gallery embedding and index size do not match."
        )

    # Cosine similarity
    similarities = cosine_similarity(
        query_embedding,
        gallery_embeddings
    )[0]

    # Sort similarity scores
    top_indices = np.argsort(
        similarities
    )[::-1][:top_k]

    elapsed_time = time.perf_counter() - start_time

    results = []

    for rank, idx in enumerate(top_indices):

        row = gallery_index.iloc[int(idx)]

        filename = row["relative_path"].split("/")[-1]
        label = row["label"]

        results.append({
            "rank": rank + 1,
            "filename": filename,
            "label": label,
            "similarity": float(similarities[idx])
        })

    return results, elapsed_time


# =====================================================
# 11. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🏥 Medical Imaging")

    st.caption("Chest X-Ray Retrieval System")

    st.divider()

    st.markdown("### Retrieval Settings")

    model_name = st.selectbox(
        "Feature Extraction Model",
        ["CNN", "MobileNetV2", "DenseNet121"]
    )

    st.caption(
        MODEL_DESCRIPTIONS[model_name]
    )

    top_k = st.selectbox(
        "Number of Results",
        [5, 10]
    )

    st.markdown("### Similarity Method")

    st.info("Cosine Similarity")

    st.divider()

    st.markdown("### Gallery Information")

    st.metric("Total Images", "5,217")
    st.metric("NORMAL", "1,341")
    st.metric("PNEUMONIA", "3,876")

    st.divider()

    st.caption(
        "Academic Medical Image Retrieval Research"
    )


# =====================================================
# 12. MAIN HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🏥 Chest X-Ray Image Retrieval</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Medical Imaging Research Platform | '
    'Deep Learning-Based Image Similarity Search'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="disclaimer">'
    '<b>Research Notice:</b> This application is developed for '
    'academic research and educational purposes. It is not intended '
    'to provide medical diagnosis or replace professional radiological assessment.'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# 13. SYSTEM OVERVIEW
# =====================================================

st.markdown(
    '<div class="section-title">System Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Gallery Images</div>
        <div class="metric-value">5,217</div>
        <div class="metric-note">Training dataset</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">NORMAL Images</div>
        <div class="metric-value">1,341</div>
        <div class="metric-note">Gallery category</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">PNEUMONIA Images</div>
        <div class="metric-value">3,876</div>
        <div class="metric-note">Gallery category</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">Available Models</div>
        <div class="metric-value">3</div>
        <div class="metric-note">CNN architectures</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 14. UPLOAD QUERY IMAGE
# =====================================================

st.write("")

st.markdown(
    '<div class="section-title">01. Upload Query Image</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.25, 1])

with left:

    uploaded_file = st.file_uploader(
        "Upload Chest X-Ray Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        query_image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.image(
            query_image,
            caption="Uploaded Query Image",
            use_container_width=True
        )

        st.caption(
            f"File: {uploaded_file.name}"
        )

        st.caption(
            f"Dimensions: {query_image.width} × "
            f"{query_image.height} pixels"
        )

with right:

    st.markdown("### Retrieval Configuration")

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Selected Model</div>
            <div class="metric-value" style="font-size:23px;">
                {model_name}
            </div>
            <div class="metric-note">
                {MODEL_DESCRIPTIONS[model_name]}
            </div>
            <hr>
            <div class="metric-label">Similarity Method</div>
            <b>Cosine Similarity</b>
            <br><br>
            <div class="metric-label">Number of Results</div>
            <b>Top-{top_k}</b>
            <br><br>
            <div class="metric-label">Input Size</div>
            <b>224 × 224 pixels</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# =====================================================
# 15. START RETRIEVAL
# =====================================================

st.write("")

if uploaded_file is not None:

    if st.button(
        "🔍 Search Similar Images",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Processing image and searching the gallery..."
            ):

                results, elapsed_time = perform_retrieval(
                    query_image,
                    model_name,
                    top_k
                )

            st.session_state["retrieval_results"] = results
            st.session_state["retrieval_time"] = elapsed_time
            st.session_state["retrieval_model"] = model_name
            st.session_state["retrieval_top_k"] = top_k
            st.session_state["retrieval_file"] = uploaded_file.name

            st.success(
                "Image retrieval completed successfully!"
            )

        except Exception as e:

            st.error(
                f"Retrieval failed: {str(e)}"
            )

else:

    st.info(
        "Please upload a chest X-ray image to begin retrieval."
    )


# =====================================================
# 16. DISPLAY RETRIEVAL RESULTS
# =====================================================

if "retrieval_results" in st.session_state:

    results = st.session_state["retrieval_results"]

    retrieval_time = st.session_state["retrieval_time"]

    result_model = st.session_state["retrieval_model"]

    result_top_k = st.session_state["retrieval_top_k"]

    st.divider()

    st.markdown(
        '<div class="section-title">02. Retrieval Results</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "Selected Model",
            result_model
        )

    with m2:
        st.metric(
            "Retrieved Images",
            len(results)
        )

    with m3:
        st.metric(
            "Retrieval Time",
            f"{retrieval_time:.3f} sec"
        )

    st.write("")

    st.markdown("### Most Similar Images")

    st.caption(
        f"Top-{result_top_k} results ranked by cosine similarity."
    )

    for start in range(0, len(results), 5):

        row_results = results[start:start + 5]

        columns = st.columns(5)

        for col, result in zip(columns, row_results):

            with col:

                result_image = load_gallery_image(
                    result["label"],
                    result["filename"]
                )

                st.image(
                    result_image,
                    use_container_width=True
                )

                st.markdown(
                    f"**Rank {result['rank']}**"
                )

                if result["label"] == "NORMAL":
                    st.success("NORMAL")
                else:
                    st.warning("PNEUMONIA")

                score = result["similarity"]

                st.progress(
                    max(0.0, min(1.0, score))
                )

                st.markdown(
                    f"**Similarity: {score * 100:.2f}%**"
                )

                st.caption(
                    result["filename"]
                )

    # Retrieval summary table
    st.write("")

    st.markdown("### Retrieval Summary")

    summary_data = []

    for result in results:

        summary_data.append({
            "Rank": result["rank"],
            "Image": result["filename"],
            "Label": result["label"],
            "Cosine Similarity": round(
                result["similarity"], 4
            ),
            "Similarity (%)": round(
                result["similarity"] * 100, 2
            )
        })

    summary_df = pd.DataFrame(summary_data)

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 17. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#60788B;
        padding:20px;
        background:#FFFFFF;
        border:1px solid #D5E1E9;
        border-radius:12px;
    ">
        <b style="color:#173B57; font-size:17px;">
            🏥 Chest X-Ray Image Retrieval System
        </b>
        <br><br>
        Medical Imaging Research · Deep Learning · Image Retrieval
        <br><br>
        <small>
            For academic and educational purposes only.
            Not intended for medical diagnosis.
        </small>
    </div>
    """,
    unsafe_allow_html=True
)
