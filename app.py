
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
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RADIAL | Chest X-Ray Retrieval",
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
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F1F6F4;
    color: #193B40;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123F46, #0D343B);
    border-right: 1px solid #245B60;
}

section[data-testid="stSidebar"] * {
    color: #F4FAF8;
}

section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {
    background: #20545B;
    border-radius: 10px;
}

.sidebar-brand {
    text-align: center;
    padding: 15px 5px 22px;
}

.sidebar-brand .logo {
    font-size: 42px;
}

.sidebar-brand h1 {
    color: white;
    font-size: 29px;
    font-weight: 800;
    letter-spacing: 3px;
    margin: 0;
}

.sidebar-brand p {
    color: #BBD5D0;
    font-size: 11px;
    letter-spacing: 2px;
}

.sidebar-info {
    background: #1A4B52;
    border: 1px solid #397177;
    padding: 15px;
    border-radius: 14px;
    margin-top: 25px;
}

.sidebar-info .small {
    color: #BBD5D0;
    font-size: 11px;
}

.sidebar-info .big {
    color: white;
    font-size: 25px;
    font-weight: 800;
}

.hero {
    background: linear-gradient(115deg, #DCEEEA, #F9FCFB 62%, #D4E9E5);
    border: 1px solid #D5E7E2;
    border-radius: 22px;
    padding: 30px 34px;
    margin-bottom: 22px;
}

.hero-tag {
    display: inline-block;
    background: #C6E7E1;
    color: #17636A;
    padding: 6px 13px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}

.hero h1 {
    color: #123F46;
    font-size: 37px;
    line-height: 1.12;
    font-weight: 800;
    margin: 15px 0 8px;
}

.hero p {
    color: #536C6D;
    font-size: 15px;
    margin: 0;
}

.status-pill {
    display: inline-block;
    background: white;
    border: 1px solid #D9EAE5;
    border-radius: 30px;
    padding: 8px 13px;
    color: #18734F;
    font-size: 12px;
    font-weight: 700;
}

.metric-card {
    background: white;
    border: 1px solid #E0EBE7;
    border-radius: 16px;
    padding: 17px 19px;
    min-height: 105px;
    box-shadow: 0 3px 12px rgba(25,59,64,.04);
}

.metric-label {
    color: #718783;
    font-size: 12px;
    font-weight: 600;
}

.metric-value {
    color: #153F46;
    font-size: 27px;
    font-weight: 800;
    margin-top: 4px;
}

.metric-note {
    color: #82938F;
    font-size: 11px;
}

.section-title {
    color: #153F46;
    font-size: 21px;
    font-weight: 800;
    margin: 22px 0 4px;
}

.section-subtitle {
    color: #718783;
    font-size: 13px;
    margin-bottom: 14px;
}

.step-number {
    display: inline-block;
    background: #167C7A;
    color: white;
    width: 31px;
    height: 31px;
    line-height: 31px;
    text-align: center;
    border-radius: 50%;
    font-weight: 800;
    margin-right: 9px;
}

.step-heading {
    color: #153F46;
    font-size: 18px;
    font-weight: 800;
}

.stButton > button {
    background: #15545B;
    color: white;
    border: none;
    border-radius: 11px;
    padding: 11px 20px;
    font-weight: 700;
    min-height: 45px;
}

.stButton > button:hover {
    background: #217A78;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #F5FAF8;
    border: 1.5px dashed #91BDB5;
    border-radius: 13px;
    padding: 12px;
}

.rank-tag {
    display: inline-block;
    background: #15545B;
    color: white;
    padding: 4px 9px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 800;
}

.label-normal {
    display: inline-block;
    background: #DDF0E7;
    color: #216B4B;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 800;
}

.label-pneumonia {
    display: inline-block;
    background: #FBE8E1;
    color: #A4513C;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 800;
}

.score-text {
    color: #153F46;
    font-size: 17px;
    font-weight: 800;
}

.disclaimer {
    background: #FFF8EE;
    border: 1px solid #F1DFC1;
    border-radius: 12px;
    padding: 13px 16px;
    color: #775B35;
    font-size: 12px;
    margin-top: 22px;
}

.footer {
    color: #849590;
    text-align: center;
    font-size: 11px;
    padding: 22px 0 8px;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD MODEL AND DATA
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

    return np.asarray(data["gallery"], dtype=np.float32)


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
# IMAGE PREPROCESSING
# =====================================================

def preprocess_image(image, model_name):
    image = image.convert("RGB").resize(IMG_SIZE)

    array = np.asarray(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)

    if model_name == "MobileNetV2":
        array = tf.keras.applications.mobilenet_v2.preprocess_input(
            array
        )

    elif model_name == "DenseNet121":
        array = tf.keras.applications.densenet.preprocess_input(
            array
        )

    # CNN sudah memiliki Rescaling di dalam model.
    return array


def extract_feature(image, model, model_name):
    array = preprocess_image(image, model_name)

    feature = model.predict(array, verbose=0)

    return np.asarray(feature, dtype=np.float32).reshape(1, -1)


# =====================================================
# RETRIEVAL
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

        filename = str(row["relative_path"]).split("/")[-1]
        label = str(row["label"]).upper()

        results.append({
            "rank": rank,
            "filename": filename,
            "label": label,
            "similarity": float(scores[idx])
        })

    return results


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="sidebar-brand">
        <div class="logo">🫁</div>
        <h1>RADIAL</h1>
        <p>MEDICAL IMAGING SYSTEM</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("### ◈ Navigation")
    st.markdown("🏠 **Dashboard**")
    st.markdown("🔎 Image Retrieval")

    st.markdown("---")

    st.markdown("### Retrieval Settings")
    st.caption("Atur model dan jumlah hasil pencarian.")

    model_name = st.selectbox(
        "Feature Extraction Model",
        ["CNN", "MobileNetV2", "DenseNet121"]
    )

    top_k = st.selectbox(
        "Number of Results",
        [5, 10]
    )

    st.markdown("""
    <div class="sidebar-info">
        <div class="small">GALLERY IMAGES</div>
        <div class="big">5,217</div>
        <hr style="border-color:#397177;">
        <div class="small">IMAGE CATEGORIES</div>
        <b>Normal · Pneumonia</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("RADIAL • Academic Research Project")
    st.caption("System Version 1.0")


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <span class="hero-tag">CHEST X-RAY IMAGE ANALYSIS</span>
    <h1>Chest X-Ray<br>Image Retrieval</h1>
    <p>
        Find visually similar chest X-ray images
        using deep learning feature extraction.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# OVERVIEW
# =====================================================

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">AVAILABLE MODELS</div>
        <div class="metric-value">03</div>
        <div class="metric-note">CNN · MobileNetV2 · DenseNet121</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">GALLERY IMAGES</div>
        <div class="metric-value">5,217</div>
        <div class="metric-note">Training image collection</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-label">IMAGE CATEGORIES</div>
        <div class="metric-value">02</div>
        <div class="metric-note">Normal and Pneumonia</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# IMAGE UPLOAD
# =====================================================

st.markdown(
    '<div class="section-title">Image Retrieval Workspace</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-subtitle">'
    'Upload a chest X-ray image and find visually similar images '
    'from the gallery.'
    '</div>',
    unsafe_allow_html=True
)

upload_col, preview_col = st.columns([1.2, 0.8], gap="large")

with upload_col:

    st.markdown("""
    <span class="step-number">1</span>
    <span class="step-heading">Upload X-Ray Image</span>
    """, unsafe_allow_html=True)

    st.caption("Pilih gambar Chest X-Ray dari perangkatmu.")

    uploaded_file = st.file_uploader(
        "Choose a chest X-ray image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

with preview_col:

    st.markdown("""
    <span class="step-number">2</span>
    <span class="step-heading">Image Preview</span>
    """, unsafe_allow_html=True)

    if uploaded_file is not None:

        query_image = Image.open(uploaded_file).convert("RGB")

        st.image(
            query_image,
            caption=f"Query Image • {uploaded_file.name}",
            use_container_width=True
        )

        st.success("Image successfully uploaded.")

    else:

        st.markdown("""
        <div style="
            background:white;
            border:1px solid #DFEAE6;
            border-radius:15px;
            padding:38px 15px;
            text-align:center;
        ">
            <div style="font-size:40px;">🩻</div>
            <b style="color:#153F46;">No image selected</b>
            <p style="color:#82938F;font-size:12px;">
                Your uploaded image will appear here.
            </p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# RETRIEVAL BUTTON
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)

button_col, config_col = st.columns([1.2, 2])

with button_col:

    st.markdown("""
    <span class="step-number">3</span>
    <span class="step-heading">Find Similar Images</span>
    """, unsafe_allow_html=True)

    st.caption("Mulai proses pencarian gambar.")

    run_retrieval = st.button(
        "🔎 Search Similar Images",
        use_container_width=True,
        disabled=uploaded_file is None
    )

with config_col:

    st.markdown(f"""
    <div style="
        background:white;
        border:1px solid #DFEAE6;
        border-radius:13px;
        padding:15px;
        margin-top:3px;
    ">
        <div style="color:#718783;font-size:11px;">
            CURRENT CONFIGURATION
        </div>
        <b style="color:#153F46;">Model: {model_name}</b>
        &nbsp; | &nbsp;
        <b style="color:#153F46;">Results: {top_k} images</b>
        <br>
        <span style="color:#718783;font-size:11px;">
            Similarity method: Cosine Similarity
        </span>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# EXECUTE RETRIEVAL
# =====================================================

if uploaded_file is not None:

    file_signature = hashlib.md5(
        uploaded_file.getvalue()
        + model_name.encode()
        + str(top_k).encode()
    ).hexdigest()

    if run_retrieval:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            with st.spinner(
                f"Searching images using {model_name}..."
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

            st.success("Image retrieval completed successfully.")

        except Exception as error:

            st.error("Retrieval process failed.")
            st.exception(error)


# =====================================================
# DISPLAY RESULTS
# =====================================================

if (
    uploaded_file is not None
    and st.session_state.get("signature") == file_signature
):

    results = st.session_state["results"]

    st.markdown("---")

    st.markdown("""
    <span class="step-number">4</span>
    <span class="step-heading">Retrieval Results</span>
    """, unsafe_allow_html=True)

    st.caption(
        "Images are ranked by highest Cosine Similarity score."
    )

    r1, r2, r3 = st.columns(3)

    with r1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">MODEL USED</div>
            <div style="color:#153F46;font-size:19px;font-weight:800;">
                {model_name}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with r2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">RETRIEVED IMAGES</div>
            <div class="metric-value">{len(results)}</div>
        </div>
        """, unsafe_allow_html=True)

    with r3:
        elapsed = st.session_state.get("elapsed", 0)

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">PROCESSING TIME</div>
            <div class="metric-value">{elapsed:.2f}s</div>
        </div>
        """, unsafe_allow_html=True)

    # Maksimal 5 kartu dalam satu baris.
    # Jika Top-K = 10, hasil otomatis menjadi 2 baris.

    for start in range(0, len(results), 5):

        batch_results = results[start:start + 5]
        result_columns = st.columns(len(batch_results))

        for col, result in zip(result_columns, batch_results):

            with col:

                gallery_image = load_gallery_image(
                    result["label"],
                    result["filename"]
                )

                st.markdown(
                    f'<span class="rank-tag">'
                    f'RANK #{result["rank"]}</span>',
                    unsafe_allow_html=True
                )

                st.image(
                    gallery_image,
                    use_container_width=True
                )

                if result["label"] == "NORMAL":

                    st.markdown(
                        '<span class="label-normal">NORMAL</span>',
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        '<span class="label-pneumonia">PNEUMONIA</span>',
                        unsafe_allow_html=True
                    )

                score = result["similarity"]

                st.markdown(f"""
                <div style="
                    margin-top:10px;
                    color:#718783;
                    font-size:11px;
                ">
                    Similarity Score
                </div>
                <div class="score-text">
                    {score * 100:.2f}%
                </div>
                """, unsafe_allow_html=True)

                st.progress(
                    float(np.clip(score, 0.0, 1.0))
                )

    # Result table
    with st.expander("View retrieval result details"):

        result_table = pd.DataFrame([
            {
                "Rank": item["rank"],
                "Image Filename": item["filename"],
                "Category": item["label"],
                "Similarity Score": round(
                    item["similarity"], 4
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
            "Download Results (CSV)",
            data=csv_data,
            file_name="chest_xray_retrieval_results.csv",
            mime="text/csv"
        )


# =====================================================
# DISCLAIMER AND FOOTER
# =====================================================

st.markdown("""
<div class="disclaimer">
    <b>Research Disclaimer</b><br>
    This application is developed for academic research and image
    retrieval purposes. Similarity scores represent visual feature
    similarity between images and do not indicate diagnostic certainty.
    This system is not intended to replace professional medical
    interpretation or clinical diagnosis.
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="footer">
    RADIAL • Chest X-Ray Image Retrieval
    • Academic Deep Learning Research Project
</div>
""", unsafe_allow_html=True)
