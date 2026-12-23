
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import numpy as np
import pandas as pd
import hashlib
import os

from io import BytesIO
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="RADIAL | Chest X-Ray Retrieval",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. KONFIGURASI DATA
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


# =========================================================
# 3. CSS TAMPILAN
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

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* SIDEBAR */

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
}

.sidebar-section {
    font-size: 10px;
    font-weight: 800;
    color: #A39498;
    letter-spacing: 1.5px;
    margin-top: 25px;
    margin-bottom: 8px;
}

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

/* JUDUL */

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

/* KARTU STATISTIK */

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

/* TOMBOL */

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

.stDownloadButton > button {
    background: #F2C94C !important;
    color: #5E162A !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 800 !important;
}

/* INPUT */

.stSelectbox label,
.stSlider label,
.stFileUploader label {
    color: #51464A !important;
    font-weight: 700 !important;
    font-size: 12px !important;
}

/* KARTU */

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #EAE2E3;
    border-radius: 12px;
}

/* LABEL HASIL */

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

/* FOOTER */

.footer {
    text-align: center;
    color: #A39498;
    font-size: 10px;
    padding: 20px 0 5px 0;
}

hr {
    border-color: #EAE2E3;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. HERO
# =========================================================

def show_hero(title, subtitle, eyebrow="RADIAL PLATFORM"):

    hero_html = f"""
    <div style="
        background: linear-gradient(115deg, #5E162A 0%, #761F36 65%, #91364D 100%);
        padding: 30px 34px;
        border-radius: 16px;
        min-height: 155px;
        font-family: Arial, sans-serif;
        position: relative;
        overflow: hidden;
    ">

        <div style="
            color: #F2C94C;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 2px;
            margin-bottom: 12px;
        ">
            {eyebrow}
        </div>

        <div style="
            color: white;
            font-size: 29px;
            font-weight: 800;
            margin-bottom: 9px;
        ">
            {title}
        </div>

        <div style="
            color: #F1DDE2;
            font-size: 13px;
            max-width: 680px;
            line-height: 1.7;
        ">
            {subtitle}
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

    components.html(hero_html, height=175)


# =========================================================
# 5. KOMPONEN TAMPILAN
# =========================================================

def show_section_title(title, description=""):

    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        <div class="section-description">{description}</div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, note=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 6. MEMUAT MODEL DAN DATA
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model(model_name):

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILES[model_name],
        repo_type=HF_REPO_TYPE
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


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
# 7. PREPROCESSING GAMBAR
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
# 8. EKSTRAKSI FITUR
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
# 9. PROSES RETRIEVAL
# =========================================================

def perform_retrieval(
    image,
    model_name,
    top_k,
    similarity_method
):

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
            "Dimensi fitur query tidak sesuai dengan embedding galeri."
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

        filename = os.path.basename(
            str(row["relative_path"])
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
# 10. FUNGSI HASIL EKSPERIMEN
# =========================================================

def find_column(dataframe, keywords):

    for column in dataframe.columns:

        normalized = str(column).lower().replace("_", "").replace(" ", "")

        for keyword in keywords:

            target = keyword.lower().replace("_", "").replace(" ", "")

            if target in normalized:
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
    description
):

    if dataframe is None or dataframe.empty:

        st.info(f"Data {chart_title} belum tersedia.")

        return

    metric_column = find_column(
        dataframe,
        metric_keywords
    )

    if metric_column is None:

        st.info(
            f"Kolom {chart_title} tidak ditemukan dalam file CSV."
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

        st.info(f"Belum ada data numerik untuk {chart_title}.")

        return

    chart_data = chart_data.set_index(
        "Model_Normalized"
    )

    st.markdown(f"**{chart_title}**")

    st.bar_chart(
        chart_data,
        y=metric_column,
        color="#761F36"
    )

    st.caption(description)


# =========================================================
# 11. SIDEBAR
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
        '<div class="sidebar-section">MENU UTAMA</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigasi",
        [
            "Beranda",
            "Image Retrieval",
            "Gallery Overview",
            "Experiment Results"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-section">INFORMASI SISTEM</div>',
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
# 12. BERANDA
# =========================================================

if page == "Beranda":

    show_hero(
        "Sistem Pencarian Gambar X-Ray",
        "Platform pencarian gambar rontgen dada berdasarkan kemiripan fitur visual menggunakan metode deep learning.",
        "SELAMAT DATANG DI RADIAL"
    )

    st.write("")

    show_section_title(
        "Ringkasan Sistem",
        "Informasi umum mengenai koleksi gambar dan model yang digunakan."
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "TOTAL GAMBAR",
            f"{GALLERY_TOTAL:,}",
            "Jumlah gambar dalam galeri"
        )

    with col2:
        metric_card(
            "GAMBAR NORMAL",
            f"{NORMAL_TOTAL:,}",
            "Kelas NORMAL"
        )

    with col3:
        metric_card(
            "GAMBAR PNEUMONIA",
            f"{PNEUMONIA_TOTAL:,}",
            "Kelas PNEUMONIA"
        )

    with col4:
        metric_card(
            "MODEL EKSTRAKTOR",
            "3",
            "Model yang tersedia"
        )

    st.write("")

    show_section_title(
        "Tentang RADIAL",
        "Mengenal fungsi dan tujuan pengembangan sistem."
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.markdown("**Apa itu RADIAL?**")

            st.write(
                "RADIAL merupakan sistem pencarian gambar X-ray dada "
                "yang digunakan untuk menemukan gambar lain dengan "
                "karakteristik visual yang mirip berdasarkan fitur "
                "yang diekstraksi menggunakan model deep learning."
            )

    with right:

        with st.container(border=True):

            st.markdown("**Tujuan Sistem**")

            st.write(
                "Sistem ini dikembangkan untuk membantu proses "
                "penelusuran gambar X-ray dan membandingkan kinerja "
                "beberapa model ekstraksi fitur dalam pencarian "
                "gambar berdasarkan kemiripan visual."
            )

    st.write("")

    show_section_title(
        "Cara Kerja Sistem",
        "Tahapan proses pencarian gambar pada RADIAL."
    )

    step1, step2, step3, step4 = st.columns(4)

    with step1:

        with st.container(border=True):

            st.markdown("### 01")

            st.markdown("**Unggah Gambar**")

            st.write(
                "Masukkan gambar X-ray dada yang ingin digunakan "
                "sebagai gambar pencarian."
            )

    with step2:

        with st.container(border=True):

            st.markdown("### 02")

            st.markdown("**Ekstraksi Fitur**")

            st.write(
                "Sistem mengambil fitur visual gambar menggunakan "
                "model CNN, MobileNetV2, atau DenseNet121."
            )

    with step3:

        with st.container(border=True):

            st.markdown("### 03")

            st.markdown("**Perhitungan Kemiripan**")

            st.write(
                "Fitur gambar dibandingkan dengan embedding "
                "gambar yang tersimpan dalam galeri."
            )

    with step4:

        with st.container(border=True):

            st.markdown("### 04")

            st.markdown("**Hasil Pencarian**")

            st.write(
                "Sistem menampilkan gambar-gambar dengan tingkat "
                "kemiripan visual tertinggi."
            )

    st.write("")

    show_section_title(
        "Model Ekstraksi Fitur",
        "Model deep learning yang tersedia pada sistem."
    )

    model1, model2, model3 = st.columns(3)

    with model1:

        with st.container(border=True):

            st.markdown("**CNN**")

            st.write("Dimensi embedding: 128")

            st.caption("Convolutional Neural Network")

    with model2:

        with st.container(border=True):

            st.markdown("**MobileNetV2**")

            st.write("Dimensi embedding: 1280")

            st.caption("Lightweight Convolutional Network")

    with model3:

        with st.container(border=True):

            st.markdown("**DenseNet121**")

            st.write("Dimensi embedding: 1024")

            st.caption("Densely Connected Convolutional Network")


# =========================================================
# 13. IMAGE RETRIEVAL
# =========================================================

elif page == "Image Retrieval":

    show_hero(
        "Image Retrieval",
        "Unggah gambar X-ray dada dan temukan gambar lain yang memiliki kemiripan visual dari galeri.",
        "PENCARIAN GAMBAR"
    )

    st.write("")

    show_section_title(
        "Pengaturan Pencarian",
        "Tentukan model, metode pengukuran, dan jumlah hasil pencarian."
    )

    with st.container(border=True):

        config1, config2, config3 = st.columns([1.2, 1, 1])

        with config1:

            selected_model = st.selectbox(
                "Feature Extractor",
                ["CNN", "MobileNetV2", "DenseNet121"]
            )

        with config2:

            top_k = st.selectbox(
                "Jumlah Hasil (Top-K)",
                [5, 10],
                index=1
            )

        with config3:

            similarity_method = st.selectbox(
                "Metode Similarity",
                [
                    "Cosine Similarity",
                    "Euclidean Distance"
                ]
            )

        st.caption(
            "Cosine Similarity: nilai lebih tinggi berarti lebih mirip. "
            "Euclidean Distance: nilai lebih rendah berarti lebih mirip."
        )

    st.write("")

    upload_col, preview_col = st.columns([1, 1])

    with upload_col:

        st.markdown("**Unggah Gambar X-Ray**")

        uploaded_file = st.file_uploader(
            "Pilih gambar",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded_file is None:

            with st.container(border=True):

                st.markdown("**Belum ada gambar dipilih**")

                st.caption(
                    "Pilih gambar X-ray berformat JPG, JPEG, atau PNG "
                    "untuk memulai pencarian."
                )

    with preview_col:

        st.markdown("**Pratinjau Gambar**")

        if uploaded_file is not None:

            query_image = Image.open(
                uploaded_file
            ).convert("RGB")

            preview_image = query_image.copy()

            preview_image.thumbnail((260, 260))

            st.image(
                preview_image,
                width=260
            )

        else:

            with st.container(border=True):

                st.caption(
                    "Pratinjau gambar akan muncul di sini setelah "
                    "gambar berhasil diunggah."
                )

    st.write("")

    find_clicked = st.button(
        "Find Similar Images",
        use_container_width=True
    )

    if "retrieval_results" not in st.session_state:
        st.session_state.retrieval_results = None

    if "retrieval_signature" not in st.session_state:
        st.session_state.retrieval_signature = None

    if uploaded_file is not None:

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
                    "Sedang mengekstraksi fitur dan mencari gambar..."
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
                    f"Proses pencarian gagal: {error}"
                )

        results = st.session_state.retrieval_results

        if results is not None:

            st.write("")

            show_section_title(
                "Hasil Pencarian",
                f"Menampilkan {len(results)} gambar dengan kemiripan visual tertinggi."
            )

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:

                metric_card(
                    "MODEL",
                    selected_model,
                    "Model ekstraksi fitur"
                )

            with result_col2:

                metric_card(
                    "METODE",
                    "Cosine" if similarity_method == "Cosine Similarity" else "Euclidean",
                    similarity_method
                )

            with result_col3:

                metric_card(
                    "JUMLAH HASIL",
                    len(results),
                    "Gambar ditemukan"
                )

            st.write("")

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

                                contained_image = ImageOps.contain(
                                    gallery_image,
                                    (190, 190)
                                )

                                square_image = Image.new(
                                    "RGB",
                                    (190, 190),
                                    (245, 242, 241)
                                )

                                x = (190 - contained_image.width) // 2
                                y = (190 - contained_image.height) // 2

                                square_image.paste(
                                    contained_image,
                                    (x, y)
                                )

                                st.image(
                                    square_image,
                                    width=190
                                )

                            except Exception:

                                st.warning("Gambar tidak tersedia.")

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
                                f"**Peringkat #{result['Rank']}**"
                            )

                            if similarity_method == "Cosine Similarity":

                                score_text = (
                                    f"{result['Similarity'] * 100:.2f}%"
                                )

                                score_label = "Similarity"

                            else:

                                score_text = (
                                    f"{result['Distance']:.4f}"
                                )

                                score_label = "Distance"

                            st.caption(
                                f"{score_label}: {score_text}"
                            )

                            st.caption(
                                result["Filename"]
                            )

            st.write("")

            show_section_title(
                "Ringkasan Hasil",
                "Informasi lengkap gambar yang berhasil ditemukan."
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
                "Unduh Hasil Pencarian",
                data=csv_data,
                file_name="radial_retrieval_results.csv",
                mime="text/csv"
            )

    else:

        if find_clicked:

            st.warning(
                "Silakan unggah gambar terlebih dahulu."
            )

    st.write("")

    with st.container(border=True):

        st.markdown("**Catatan Penggunaan**")

        st.caption(
            "Hasil pencarian menunjukkan kemiripan fitur visual "
            "antara gambar yang diunggah dan gambar dalam galeri. "
            "Nilai similarity bukan tingkat keyakinan diagnosis "
            "dan tidak menggantikan interpretasi tenaga medis."
        )


# =========================================================
# 14. GALLERY OVERVIEW
# =========================================================

elif page == "Gallery Overview":

    show_hero(
        "Gallery Overview",
        "Informasi dan distribusi koleksi gambar X-ray yang digunakan sebagai galeri referensi sistem.",
        "INFORMASI DATASET"
    )

    st.write("")

    show_section_title(
        "Statistik Galeri",
        "Ringkasan jumlah gambar berdasarkan kelas."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        metric_card(
            "TOTAL GAMBAR",
            f"{GALLERY_TOTAL:,}",
            "Jumlah seluruh gambar"
        )

    with col2:

        metric_card(
            "NORMAL",
            f"{NORMAL_TOTAL:,}",
            "Kelas NORMAL"
        )

    with col3:

        metric_card(
            "PNEUMONIA",
            f"{PNEUMONIA_TOTAL:,}",
            "Kelas PNEUMONIA"
        )

    st.write("")

    show_section_title(
        "Distribusi Kelas",
        "Perbandingan jumlah gambar pada setiap kelas."
    )

    distribution_df = pd.DataFrame({
        "Kelas": ["NORMAL", "PNEUMONIA"],
        "Jumlah Gambar": [NORMAL_TOTAL, PNEUMONIA_TOTAL]
    })

    chart_col, detail_col = st.columns([1.2, 1])

    with chart_col:

        st.bar_chart(
            distribution_df.set_index("Kelas"),
            color="#761F36"
        )

    with detail_col:

        normal_percentage = NORMAL_TOTAL / GALLERY_TOTAL * 100

        pneumonia_percentage = PNEUMONIA_TOTAL / GALLERY_TOTAL * 100

        with st.container(border=True):

            st.markdown("**NORMAL**")

            st.subheader(
                f"{normal_percentage:.2f}%"
            )

            st.caption(
                f"{NORMAL_TOTAL:,} gambar"
            )

            st.divider()

            st.markdown("**PNEUMONIA**")

            st.subheader(
                f"{pneumonia_percentage:.2f}%"
            )

            st.caption(
                f"{PNEUMONIA_TOTAL:,} gambar"
            )

    st.write("")

    show_section_title(
        "Contoh Gambar Galeri",
        "Contoh gambar dari masing-masing kelas dalam dataset."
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

                st.markdown(f"**{label}**")

                st.caption(
                    f"{count:,} gambar dalam galeri"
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

                        # Ukuran gambar diperkecil

                        st.image(
                            sample_image,
                            width=180
                        )

                        st.caption(
                            sample_filename
                        )

                    else:

                        st.info(
                            "Contoh gambar tidak ditemukan."
                        )

                except Exception as error:

                    st.info(
                        f"Gambar belum dapat dimuat: {error}"
                    )

    st.write("")

    show_section_title(
        "Informasi Dataset",
        "Struktur penyimpanan gambar yang digunakan sistem."
    )

    with st.container(border=True):

        st.markdown("**Struktur Galeri**")

        st.write(
            "Galeri terdiri dari dua kelas, yaitu NORMAL dan "
            "PNEUMONIA. Setiap gambar memiliki informasi indeks "
            "pada gallery_index.csv dan embedding fitur yang "
            "dihasilkan oleh masing-masing model."
        )


# =========================================================
# 15. EXPERIMENT RESULTS
# =========================================================

elif page == "Experiment Results":

    show_hero(
        "Experiment Results",
        "Visualisasi dan perbandingan hasil evaluasi model CNN, MobileNetV2, dan DenseNet121.",
        "HASIL EKSPERIMEN"
    )

    st.write("")

    show_section_title(
        "Ringkasan Eksperimen",
        "Perbandingan performa model berdasarkan hasil evaluasi."
    )

    st.info(
        "Grafik dan tabel pada halaman ini menggunakan data CSV "
        "hasil eksperimen yang tersimpan di Hugging Face."
    )

    experiment_data = {}

    with st.spinner("Memuat data hasil eksperimen..."):

        for title, filename in EXPERIMENT_FILES.items():

            try:

                experiment_data[title] = load_experiment_csv(
                    filename
                )

            except Exception:

                experiment_data[title] = None

    with st.expander(
        "Status File Eksperimen",
        expanded=False
    ):

        for title, filename in EXPERIMENT_FILES.items():

            if experiment_data[title] is not None:

                st.success(
                    f"{title}: berhasil dimuat"
                )

            else:

                st.warning(
                    f"{title}: file belum ditemukan atau gagal dimuat"
                )

                st.caption(filename)

    main_data = experiment_data["Hasil Utama"]

    if main_data is None:

        main_data = experiment_data["Semua Metrik"]

    prepared_data = prepare_metric_data(
        main_data
    )

    st.write("")

    show_section_title(
        "Perbandingan Kinerja Model",
        "Perbandingan nilai metrik evaluasi pada setiap model."
    )

    if prepared_data is not None:

        metric_col1, metric_col2 = st.columns(2)

        with metric_col1:

            show_experiment_chart(
                prepared_data,
                ["precision@10", "precision_at_10", "p@10"],
                "Precision@10",
                "Nilai lebih tinggi menunjukkan ketepatan hasil pencarian yang lebih baik."
            )

        with metric_col2:

            show_experiment_chart(
                prepared_data,
                ["map@10", "map_at_10", "mean_average_precision"],
                "mAP@10",
                "Nilai lebih tinggi menunjukkan kualitas pemeringkatan yang lebih baik."
            )

        st.write("")

        metric_col3, metric_col4 = st.columns(2)

        with metric_col3:

            show_experiment_chart(
                prepared_data,
                ["recall@10", "recall_at_10", "r@10"],
                "Recall@10",
                "Menunjukkan cakupan gambar relevan dalam hasil pencarian."
            )

        with metric_col4:

            show_experiment_chart(
                prepared_data,
                ["ndcg@10", "ndcg_at_10"],
                "NDCG@10",
                "Menunjukkan kualitas urutan hasil pencarian."
            )

        st.write("")

        show_section_title(
            "Tabel Hasil Eksperimen",
            "Data yang digunakan dalam perbandingan model."
        )

        st.dataframe(
            main_data,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Data utama belum berhasil dimuat atau kolom nama model "
            "belum dapat dikenali. Periksa lokasi file dan nama kolom CSV."
        )

    all_metrics_data = experiment_data["Semua Metrik"]

    if all_metrics_data is not None:

        st.write("")

        with st.expander(
            "Lihat Seluruh Metrik Eksperimen",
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
                "Unduh Seluruh Metrik",
                data=csv_data,
                file_name="radial_all_experiment_metrics.csv",
                mime="text/csv"
            )

    top10_data = experiment_data["Top 10 Retrieval"]

    if top10_data is not None:

        st.write("")

        show_section_title(
            "Contoh Hasil Top 10 Retrieval",
            "Rincian hasil pencarian gambar dari eksperimen."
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
            "Unduh Data Top 10 Retrieval",
            data=csv_data,
            file_name="radial_top10_retrieval.csv",
            mime="text/csv"
        )

    st.write("")

    show_section_title(
        "Model yang Dievaluasi",
        "Model ekstraksi fitur yang digunakan dalam penelitian."
    )

    model1, model2, model3 = st.columns(3)

    with model1:

        with st.container(border=True):

            st.markdown("**CNN**")

            st.write("128 dimensi")

    with model2:

        with st.container(border=True):

            st.markdown("**MobileNetV2**")

            st.write("1280 dimensi")

    with model3:

        with st.container(border=True):

            st.markdown("**DenseNet121**")

            st.write("1024 dimensi")

    st.write("")

    with st.container(border=True):

        st.markdown("**Catatan Evaluasi**")

        st.caption(
            "Metrik eksperimen menggambarkan performa sistem "
            "dalam pencarian dan pemeringkatan gambar berdasarkan "
            "protokol evaluasi penelitian. Hasil tersebut bukan "
            "merupakan ukuran kemampuan diagnosis medis."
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
