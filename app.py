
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
# 1. PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="RADIAL | Chest X-Ray Image Retrieval",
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

IMG_SIZE = (224, 224)


# =========================================================
# 3. VISUAL DESIGN
# =========================================================

st.markdown("""
<style>

/* ===== GLOBAL ===== */

.stApp {
    background: #F1F5FC;
    color: #1D3154;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

.block-container {
    max-width: 1550px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

/* ===== SIDEBAR ===== */

section[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E3EAF5;
}

section[data-testid="stSidebar"] > div {
    background: #FFFFFF;
    padding-top: 1.5rem;
}

section[data-testid="stSidebar"] * {
    color: #1D3154;
}

.brand {
    text-align: center;
    padding: 10px 0 25px;
}

.brand-icon {
    width: 65px;
    height: 65px;
    background: #EAF2FF;
    border-radius: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 35px;
    margin: auto auto 12px;
}

.brand-name {
    font-size: 25px;
    font-weight: 850;
    letter-spacing: 1px;
    color: #18345F;
}

.brand-caption {
    color: #7588A8;
    font-size: 10px;
    margin-top: 3px;
}

.sidebar-section {
    color: #8B9BB5;
    font-size: 10px;
    font-weight: 750;
    letter-spacing: 1.4px;
    margin: 23px 0 12px;
}

.nav-active {
    background: #DCEAFF;
    color: #2169D8;
    padding: 12px 14px;
    border-radius: 10px;
    font-size: 13px;
    font-weight: 750;
}

.nav-item {
    color: #405573;
    padding: 11px 14px;
    font-size: 13px;
}

.sidebar-info {
    background: #EDF4FF;
    border: 1px solid #D8E7FF;
    border-radius: 13px;
    padding: 15px;
    margin-top: 18px;
}

.sidebar-info-number {
    font-size: 25px;
    font-weight: 800;
    color: #1D3154;
}

.sidebar-info-label {
    font-size: 11px;
    color: #607A9F;
}

/* ===== HERO ===== */

.hero-card {
    background: linear-gradient(
        110deg,
        #E7F0FF 0%,
        #D7E7FF 58%,
        #C8DFFF 100%
    );
    border: 1px solid #D6E5FA;
    border-radius: 19px;
    padding: 25px 28px;
    min-height: 220px;
    overflow: hidden;
}

.hero-tag {
    display: inline-block;
    background: #C6DEFF;
    color: #1762C7;
    padding: 6px 12px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .7px;
    margin-bottom: 12px;
}

.hero-title {
    color: #1B3158;
    font-size: clamp(30px, 3.5vw, 47px);
    line-height: 1.05;
    letter-spacing: -1.8px;
    font-weight: 850;
}

.hero-title span {
    color: #246BD7;
}

.hero-desc {
    color: #526C94;
    font-size: 12px;
    line-height: 1.7;
    margin-top: 13px;
    max-width: 430px;
}

.hero-image {
    border-radius: 14px;
    overflow: hidden;
}

/* ===== SECTION LABELS ===== */

.section-title {
    font-size: 17px;
    font-weight: 800;
    color: #1D3154;
    letter-spacing: -.3px;
}

.section-desc {
    color: #8292AA;
    font-size: 11px;
    line-height: 1.6;
    margin-top: 4px;
}

.section-number {
    width: 28px;
    height: 28px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: #4389EF;
    color: white;
    border-radius: 50%;
    font-weight: 800;
    font-size: 12px;
}

/* ===== STAT CARDS ===== */

.stat-card {
    background: #FFFFFF;
    border: 1px solid #E0E9F6;
    border-radius: 15px;
    padding: 16px;
    min-height: 90px;
    box-shadow: 0 4px 15px rgba(45, 88, 145, .035);
}

.stat-icon {
    width: 43px;
    height: 43px;
    background: #EAF2FF;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
}

.stat-value {
    font-size: 25px;
    font-weight: 850;
    color: #1D3154;
    line-height: 1.2;
}

.stat-label {
    color: #788BA9;
    font-size: 11px;
    margin-top: 3px;
}

/* ===== CONTENT CARDS ===== */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF;
    border: 1px solid #E0E9F6;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(45, 88, 145, .035);
}

/* ===== UPLOADER ===== */

[data-testid="stFileUploader"] {
    background: #F7FAFF;
    border: 1px dashed #8DB8F6;
    border-radius: 13px;
    padding: 13px;
}

[data-testid="stFileUploader"] section {
    background: transparent;
    border: none;
}

[data-testid="stFileUploader"] label {
    color: #304B73 !important;
    font-size: 12px;
    font-weight: 650;
}

/* ===== INPUTS ===== */

.stSelectbox label {
    color: #405573 !important;
    font-size: 11px;
    font-weight: 700;
}

div[data-baseweb="select"] > div {
    border: 1px solid #DCE6F3;
    border-radius: 9px;
    background: white;
}

/* ===== BUTTONS ===== */

.stButton > button {
    background: linear-gradient(100deg, #438DF3, #2169D8);
    color: #FFFFFF !important;
    border: none;
    border-radius: 30px;
    min-height: 45px;
    font-weight: 750;
    box-shadow: 0 5px 13px rgba(43, 111, 215, .15);
}

.stButton > button:hover {
    background: #195FC8;
    color: #FFFFFF !important;
    border: none;
}

.stDownloadButton > button {
    background: #EAF2FF;
    color: #246BD7 !important;
    border: 1px solid #C9DEFF;
    border-radius: 9px;
    font-weight: 700;
    min-height: 40px;
}

/* ===== RESULT GALLERY ===== */

.result-card {
    background: #FFFFFF;
    border: 1px solid #DCE7F6;
    border-radius: 12px;
    padding: 8px;
}

.result-rank {
    display: inline-block;
    background: #4389EF;
    color: white;
    padding: 4px 8px;
    border-radius: 7px;
    font-size: 10px;
    font-weight: 800;
}

.result-label {
    display: inline-block;
    padding: 5px 9px;
    border-radius: 20px;
    font-size: 9px;
    font-weight: 800;
    margin: 5px 0;
}

.label-normal {
    background: #DDF4EE;
    color: #16866C;
}

.label-pneumonia {
    background: #FFF0E8;
    color: #C55B3D;
}

.result-score {
    color: #203A62;
    font-size: 12px;
    font-weight: 800;
    margin: 5px 0;
}

/* ===== INFORMATION STRIP ===== */

.action-strip {
    background: linear-gradient(100deg, #DCEAFF, #EAF2FF);
    border: 1px solid #D3E3FA;
    border-radius: 13px;
    padding: 13px 16px;
}

/* ===== DISCLAIMER ===== */

.disclaimer {
    background: #E4EEFF;
    border: 1px solid #D0E0FA;
    border-radius: 12px;
    padding: 14px 16px;
    color: #49658D;
    font-size: 11px;
    line-height: 1.7;
}

/* ===== FOOTER ===== */

.footer {
    border-top: 1px solid #DFE7F2;
    margin-top: 30px;
    padding-top: 15px;
    color: #8393AA;
    font-size: 10px;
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

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


@st.cache_data(show_spinner=False)
def load_embeddings(model_name):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=EMBEDDING_FILES[model_name],
        repo_type="dataset"
    )

    data = np.load(path)

    return np.asarray(
        data["gallery"],
        dtype=np.float32
    )


@st.cache_data(show_spinner=False)
def load_gallery_index():

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=GALLERY_INDEX_FILE,
        repo_type="dataset"
    )

    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_gallery_image(label, filename):

    path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"gallery/{label}/{filename}",
        repo_type="dataset"
    )

    return Image.open(path).convert("RGB")


@st.cache_data(show_spinner=False)
def load_hero_image():

    index = load_gallery_index()

    normal_images = index[
        index["label"].astype(str).str.upper() == "NORMAL"
    ]

    if normal_images.empty:
        return None

    relative_path = str(
        normal_images.iloc[0]["relative_path"]
    ).replace("\\", "/")

    filename = relative_path.split("/")[-1]

    return load_gallery_image(
        "NORMAL",
        filename
    )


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

    # CNN already contains its own Rescaling layer.

    return image_array


# =========================================================
# 6. FEATURE EXTRACTION
# =========================================================

def extract_feature(image, model, model_name):

    processed = preprocess_image(
        image,
        model_name
    )

    feature = model.predict(
        processed,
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

        results.append({
            "Rank": rank,
            "Filename": filename,
            "Label": str(row["label"]).upper(),
            "Similarity": float(similarities[index])
        })

    return results


# =========================================================
# 8. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🫁</div>
        <div class="brand-name">RADIAL</div>
        <div class="brand-caption">Medical Imaging System</div>
    </div>

    <div class="nav-active">
        ⌂ &nbsp; Dashboard
    </div>

    <div class="nav-item">
        ⌕ &nbsp; Image Retrieval
    </div>

    <div class="sidebar-section">RETRIEVAL SETTINGS</div>
    """, unsafe_allow_html=True)

    selected_model = st.selectbox(
        "Feature Extractor",
        ["CNN", "MobileNetV2", "DenseNet121"],
        index=0
    )

    top_k = st.selectbox(
        "Top-K Results",
        [5, 10],
        index=0
    )

    st.markdown("""
    <div class="sidebar-info">
        <div style="font-size:18px;">▥</div>
        <div class="sidebar-info-number">5,217</div>
        <div class="sidebar-info-label">Gallery Images</div>
    </div>

    <div style="
        margin-top:80px;
        padding-top:15px;
        border-top:1px solid #E3EAF5;
        text-align:center;
        color:#8092AF;
        font-size:10px;
        line-height:1.8;
    ">
        ✧ &nbsp; RADIAL v1.0<br>
        UMM · 2026
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. HERO HEADER
# =========================================================

with st.container(border=True):

    hero_left, hero_right = st.columns(
        [1.15, 1],
        gap="medium",
        vertical_alignment="center"
    )

    with hero_left:

        st.markdown("""
        <div class="hero-tag">
            AI-POWERED IMAGE RETRIEVAL
        </div>

        <div class="hero-title">
            Chest X-Ray<br>
            <span>Image Retrieval</span>
        </div>

        <div class="hero-desc">
            Find visually similar chest X-ray images
            using deep learning feature extraction.
        </div>
        """, unsafe_allow_html=True)

    with hero_right:

        try:
            hero_image = load_hero_image()

            if hero_image is not None:
                st.image(
                    hero_image,
                    use_container_width=True
                )
        except Exception:
            st.markdown("""
            <div style="
                height:170px;
                background:linear-gradient(120deg,#D3E5FF,#B6D2F8);
                border-radius:14px;
                display:flex;
                align-items:center;
                justify-content:center;
                color:#3478E5;
                font-size:55px;
            ">
                🫁
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 10. STATISTICS
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

stat1, stat2, stat3 = st.columns(3, gap="medium")

with stat1:

    st.markdown("""
    <div class="stat-card">
        <div style="display:flex;align-items:center;gap:13px;">
            <div class="stat-icon">▤</div>
            <div>
                <div class="stat-value">5,217</div>
                <div class="stat-label">Gallery Images</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with stat2:

    st.markdown("""
    <div class="stat-card">
        <div style="display:flex;align-items:center;gap:13px;">
            <div class="stat-icon">♧</div>
            <div>
                <div class="stat-value">03</div>
                <div class="stat-label">Feature Extractors</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with stat3:

    st.markdown("""
    <div class="stat-card">
        <div style="display:flex;align-items:center;gap:13px;">
            <div class="stat-icon">▦</div>
            <div>
                <div class="stat-value">02</div>
                <div class="stat-label">Image Categories</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 11. UPLOAD AND PREVIEW
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

upload_col, preview_col = st.columns(
    [1, 1],
    gap="medium"
)

uploaded_file = None

with upload_col:

    with st.container(border=True):

        st.markdown("""
        <div style="display:flex;gap:12px;align-items:center;">
            <span class="section-number">1</span>
            <div>
                <div class="section-title">Upload X-Ray Image</div>
                <div class="section-desc">
                    Select an image from your device.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Drag and drop or choose an image",
            type=["jpg", "jpeg", "png"],
            label_visibility="visible"
        )

        st.caption(
            "Supported formats: JPG, JPEG, PNG"
        )


with preview_col:

    with st.container(border=True):

        st.markdown("""
        <div style="display:flex;gap:12px;align-items:center;">
            <span class="section-number">2</span>
            <div>
                <div class="section-title">Image Preview</div>
                <div class="section-desc">
                    Review your selected X-ray image.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if uploaded_file is not None:

            preview_image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                preview_image,
                use_container_width=True
            )

            st.success(
                f"Image loaded: {uploaded_file.name}"
            )

        else:

            st.markdown("""
            <div style="
                height:150px;
                background:#F5F8FD;
                border:1px dashed #C6D9F5;
                border-radius:12px;
                display:flex;
                align-items:center;
                justify-content:center;
                text-align:center;
                color:#8295B2;
                font-size:12px;
            ">
                🩻 &nbsp; Image preview will appear here
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 12. RETRIEVAL ACTION BAR
# =========================================================

st.markdown("<br>", unsafe_allow_html=True)

with st.container(border=True):

    action_left, action_button_col, action_right = st.columns(
        [1.15, 1.2, 1.2],
        vertical_alignment="center"
    )

    with action_left:

        st.markdown("""
        <div style="display:flex;gap:10px;align-items:center;">
            <span class="section-number">3</span>
            <div>
                <div class="section-title" style="font-size:14px;">
                    Find Similar Images
                </div>
                <div class="section-desc">
                    Start the retrieval process.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with action_button_col:

        search_button = st.button(
            "⌕  Search Similar Images  →",
            use_container_width=True,
            disabled=uploaded_file is None
        )

    with action_right:

        st.markdown(f"""
        <div style="
            border-left:2px solid #B7D2FA;
            padding-left:13px;
            font-size:10px;
            color:#526D96;
            line-height:1.8;
        ">
            <b>Using: {selected_model}</b> &nbsp; | &nbsp;
            Top-{top_k} Results<br>
            Similarity: Cosine Similarity
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 13. RUN RETRIEVAL
# =========================================================

if search_button and uploaded_file is not None:

    file_hash = hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()

    signature = (
        file_hash,
        selected_model,
        top_k
    )

    st.session_state["retrieval_signature"] = signature
    st.session_state.pop("retrieval_results", None)

    try:

        query_image = Image.open(
            uploaded_file
        ).convert("RGB")

        with st.spinner(
            f"Searching gallery using {selected_model}..."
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

        st.success("Image retrieval completed.")

    except Exception as error:

        st.session_state.pop(
            "retrieval_results",
            None
        )

        st.error("Retrieval process failed.")
        st.exception(error)


# =========================================================
# 14. DISPLAY RESULTS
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

        results_col, table_col = st.columns(
            [2.3, 1],
            gap="medium"
        )

        # ---------------------------------------------
        # RESULT GALLERY
        # ---------------------------------------------

        with results_col:

            with st.container(border=True):

                st.markdown("""
                <div class="section-title">
                    ▥ &nbsp; Retrieval Results
                </div>
                <div class="section-desc">
                    Images are ranked by highest similarity score.
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                for start in range(
                    0,
                    len(retrieval_results),
                    5
                ):

                    batch = retrieval_results[
                        start:start + 5
                    ]

                    cols = st.columns(
                        len(batch),
                        gap="small"
                    )

                    for col, result in zip(
                        cols,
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
                                        #{result['Rank']}
                                    </div>

                                    <div style="
                                        font-size:10px;
                                        color:#526783;
                                        margin-top:5px;
                                        overflow-wrap:anywhere;
                                    ">
                                        {result['Filename']}
                                    </div>

                                    <span class="result-label
                                    {'label-normal' if result['Label'] == 'NORMAL' else 'label-pneumonia'}">
                                        {result['Label']}
                                    </span>

                                    <div class="result-score">
                                        {result['Similarity'] * 100:.2f}%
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

                            except Exception:
                                st.warning(
                                    "Image could not be loaded."
                                )


        # ---------------------------------------------
        # RESULT DETAILS
        # ---------------------------------------------

        with table_col:

            with st.container(border=True):

                st.markdown(
                    "### Result Details"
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
                    hide_index=True,
                    height=300
                )

                csv_data = display_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "↓ Download CSV",
                    data=csv_data,
                    file_name="radial_retrieval_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.markdown("<br>", unsafe_allow_html=True)

                st.markdown(
                    f"""
                    <div class="section-desc">
                        <b>Model:</b> {selected_model}<br>
                        <b>Retrieved:</b> {len(retrieval_results)} images<br>
                        <b>Execution:</b> {st.session_state.get("retrieval_time", 0):.2f} seconds
                    </div>
                    """,
                    unsafe_allow_html=True
                )


        # ---------------------------------------------
        # DISCLAIMER
        # ---------------------------------------------

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="disclaimer">
            <b>🛡 Research Disclaimer:</b>
            Similarity scores represent feature similarity between
            images. They do not indicate diagnostic certainty or
            clinical confidence. This system is intended for research
            and image retrieval purposes, not as a replacement for
            professional medical interpretation.
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <b style="color:#3478E5;">RADIAL</b>
    &nbsp; · &nbsp; Chest X-Ray Image Retrieval System
    <span style="float:right;">Medical Imaging Research · 2026</span>
</div>
""", unsafe_allow_html=True)
