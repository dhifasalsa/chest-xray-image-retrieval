# RADIAL — Chest X-Ray Image Retrieval

RADIAL (*Radiology Image Retrieval*) merupakan sistem pencarian gambar Chest X-Ray berbasis *deep learning* yang digunakan untuk menemukan gambar dengan kemiripan fitur visual dari sebuah galeri referensi.

Sistem ini menggunakan tiga model ekstraksi fitur, yaitu CNN, MobileNetV2, dan DenseNet121, dengan metode pengukuran kemiripan Cosine Similarity dan Euclidean Distance.

## Fitur Utama

- Pencarian gambar berdasarkan kemiripan fitur visual.
- Pemilihan model ekstraksi fitur.
- Pengaturan jumlah hasil pencarian (Top-5 dan Top-10).
- Perbandingan metode Cosine Similarity dan Euclidean Distance.
- Visualisasi hasil pencarian dan evaluasi eksperimen melalui dashboard interaktif.
- Unduh hasil pencarian dalam format CSV.

## Dataset

Galeri referensi terdiri dari 5.217 gambar Chest X-Ray dengan dua kelas:

| Kelas | Jumlah |
|---|---:|
| NORMAL | 1.341 |
| PNEUMONIA | 3.876 |
| **Total** | **5.217** |

Model, embedding, dan dataset galeri disimpan melalui Hugging Face.

**Dataset & Model:** [Hugging Face Repository](https://huggingface.co/datasets/dhifasalsa/chest-xray-retrieval-gallery)

## Model yang Digunakan

| Model | Dimensi Embedding |
|---|---:|
| CNN | 128 |
| MobileNetV2 | 1.280 |
| DenseNet121 | 1.024 |

## Hasil Eksperimen

Hasil pengujian menunjukkan:

- **MobileNetV2 + Euclidean Distance** memperoleh Macro Precision@10 tertinggi sebesar 0,7984.
- **DenseNet121 + Cosine Similarity** memperoleh mAP@10 sebesar 0,7843.
- **CNN** memiliki waktu ekstraksi fitur tercepat, yaitu 46,1 detik.
- **CNN** memiliki waktu pencarian tercepat, yaitu 0,5094 ms/query.

## Dashboard

RADIAL memiliki tiga halaman utama:

1. **Overview:** Informasi sistem, statistik dataset, distribusi kelas, dan model.
2. **Image Retrieval:** Unggah gambar dan tampilkan hasil pencarian gambar serupa.
3. **Experiment Results:** Visualisasi dan perbandingan hasil evaluasi model.

## Teknologi

- Python
- TensorFlow / Keras
- Streamlit
- NumPy
- Pandas
- Pillow
- Scikit-learn
- Hugging Face Hub

## Instalasi dan Menjalankan Aplikasi

Clone repository:

```bash
git clone https://github.com/dhifasalsa/chest-xray-image-retrieval.git
cd chest-xray-image-retrieval
```

Instal dependensi:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

## Disclaimer

RADIAL dikembangkan untuk keperluan akademik dan penelitian. Hasil pencarian menunjukkan kemiripan fitur visual gambar dan bukan merupakan diagnosis medis.

## Live Dashboard

[Open chest-xray-retrieval Dashboard](https://chest-xray-retrieval.streamlit.app/)

---

---

**Author:** [Nadhifa Fairuz S - 2023_003](https://github.com/dhifasalsa)
[Elsa Dewi R.s - _2023-011](https://github.com/Soncielblue).

**Hugging Face:** [dhifasalsa](https://huggingface.co/dhifasalsa)
