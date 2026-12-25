# 🎨 BatikVision
### Klasifikasi Motif Batik Indonesia Berbasis Deep Learning (Custom CNN & ResNet50) dengan Deployment Flask

[![Live Demo](https://img.shields.io/badge/Live%20Demo-fafarrel.pythonanywhere.com-2E7D32?logo=python&logoColor=white)](https://fafarrel.pythonanywhere.com)
[![Flask Web App](https://img.shields.io/badge/Web%20App-Flask%20%2B%20HTML%2FCSS%2FJS-1B130E?logo=flask&logoColor=white)](app.py)
[![Python 100%](https://img.shields.io/badge/Python-100%25-3776AB?logo=python&logoColor=white)](train_model.py)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-API-D00000?logo=keras&logoColor=white)](https://keras.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div align="center">
  <img src="https://img.shields.io/badge/Test%20Accuracy-100.00%25-brightgreen" alt="Best test accuracy">
  <img src="https://img.shields.io/badge/Holdout%20(225)-99.11%25-2E7D32" alt="Holdout accuracy">
  <img src="https://img.shields.io/badge/Models-2%20(CNN%20%26%20ResNet50)-1B3B6F" alt="Two models">
  <img src="https://img.shields.io/badge/Classes-5%20Motif%20Batik-8D5524" alt="Five classes">
  <img src="https://img.shields.io/badge/Dataset-5%2C225%20Images-D4A04B" alt="5,225 images">
</div>

<div align="center">
  <h3>Melestarikan Warisan Batik Nusantara Melalui Kecerdasan Buatan</h3>
  <p>Kenali Motif · Pahami Filosofi · Lestarikan Budaya</p>
</div>

---

## 📋 Daftar Isi

- [Ringkasan Proyek](#-ringkasan-proyek)
- [Dataset](#-dataset)
- [Preprocessing & Augmentasi Data](#-preprocessing--augmentasi-data)
- [Arsitektur Model Deep Learning](#-arsitektur-model-deep-learning)
- [Perbandingan Kinerja & Efisiensi Model](#-perbandingan-kinerja--efisiensi-model)
- [Kinerja Detail per Kelas](#-kinerja-detail-per-kelas)
- [Analisis Kesalahan (Error Analysis)](#-analisis-kesalahan-error-analysis)
- [Fitur Aplikasi Web AI (Flask)](#-fitur-aplikasi-web-ai-flask)
- [Instalasi & Penggunaan](#-instalasi--penggunaan)
- [Tautan Demo Langsung](#-tautan-demo-langsung)
- [Struktur Repositori](#-struktur-repositori)
- [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
- [Pengembangan Selanjutnya](#-pengembangan-selanjutnya)
- [Referensi](#-referensi)
- [Ucapan Terima Kasih](#-ucapan-terima-kasih)
- [Identitas Pengembang, Kontak & Lisensi](#-identitas-pengembang-kontak--lisensi)
- [Statistik Singkat](#-statistik-singkat)

---

## 🎯 Ringkasan Proyek

**BatikVision** adalah aplikasi AI berbasis web (**Flask**) untuk mengklasifikasikan **5 motif batik klasik Indonesia** — *Batik Kawung, Batik Megamendung, Batik Parang, Batik Sidomukti, dan Batik Truntum* — secara otomatis dari citra kain batik, sekaligus menyajikan **persentase keyakinan prediksi, asal daerah, filosofi budaya, ciri visual khas, dan penggunaan tradisionalnya**.

Proyek ini membandingkan dua arsitektur Deep Learning yang berbeda secara adil pada split evaluasi murni tanpa *data leakage*: **Model A (Custom CNN)** yang dilatih dari nol (*from scratch*) dan **Model B (Transfer Learning ResNet50)** berbasis bobot pretrained ImageNet.

### 🎓 Identitas Akademik (Kolom Spreadsheet UAP)

| Kolom Spreadsheet | Informasi Proyek |
|---|---|
| **Theme** | Culture (Kebudayaan) |
| **Name** | Muh. Farrell Fawwaz Annaufal |
| **Student ID / NIM** | `202510370110283` |
| **Project Title** | BatikVision: Klasifikasi Motif Batik Indonesia Berbasis Deep Learning (CNN & ResNet50) dengan Deployment Flask |
| **Data Types** | Data Gambar / Image Data (Motif Batik, 5.225 Citra — 5 Kelas Target) |
| **Institusi** | Laboratorium Informatika — Universitas Muhammadiyah Malang (UAP Pembelajaran Mesin) |

### 🌟 Sorotan Utama
- **5.225 citra RGB (`224×224` px)** pada 5 kelas motif klasik seimbang dengan **0 duplikat lintas split** (terverifikasi hash MD5).
- Perbandingan dua arsitektur Deep Learning: **Custom CNN** (`93,33%` Test Acc) vs **Transfer Learning ResNet50** (`100,00%` Test Acc / `99,11%` pada 225 citra *holdout* asli).
- Pipeline modular 100% Python: **5 skrip pipeline terstruktur** (`pipeline/01_eda.py` – `pipeline/05_evaluation.py`) dan artefak evaluasi CSV/JSON/PNG di folder [`results/`](results/).
- Aplikasi Web **Flask** responsif dengan fitur unggah `.jpg`/`.png`, 5 sampel uji instan, mode **Bandingkan Kedua Model (Side-by-Side)**, dashboard evaluasi interaktif, serta ensiklopedia budaya 5 motif batik.

---

## 📊 Dataset

### Informasi Dataset

| Atribut | Keterangan |
|---|---|
| **Sumber Dataset** | Kumpulan Citra Motif Batik Nusantara (`dataset_batik_fix` / Roboflow–Kaggle Indonesian Batik Motifs) |
| **Citra Sumber Asli (5 Kelas)** | 750 citra (150 citra/kelas) |
| **Total Dataset Setelah Augmentasi `train`** | **5.225 citra** (memenuhi syarat minimal $\ge 5.000$ data & $\ge 3$ kelas) |
| **Kelas Motif Target** | 5 kelas (`batik_kawung`, `batik_megamendung`, `batik_parang`, `batik_sidomukti`, `batik_truntum`*) |
| **Dimensi Input Model** | `224 × 224 × 3` (RGB) |
| **Keseimbangan Kelas** | Seimbang sempurna (`1.045` citra/kelas) |
| **Duplikat Lintas Split (MD5)** | **0** (*Zero Data Leakage*) |

*\*Catatan: folder sumber `batik_tuntrum` dinormalisasi labelnya menjadi `batik_truntum` (Batik Truntum).*

### Distribusi Kelas & Split

| Kelas Motif Batik | Asal Daerah | Train Asli | Train Augmentasi | Train Total | Validation (Asli) | Test (Asli) | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| **Batik Kawung** | Yogyakarta & Surakarta | 105 | 895 | 1.000 | 30 | 15 | 1.045 |
| **Batik Megamendung** | Cirebon, Jawa Barat | 105 | 895 | 1.000 | 30 | 15 | 1.045 |
| **Batik Parang** | Keraton Yogyakarta & Solo | 105 | 895 | 1.000 | 30 | 15 | 1.045 |
| **Batik Sidomukti** | Surakarta (Solo) | 105 | 895 | 1.000 | 30 | 15 | 1.045 |
| **Batik Truntum** | Surakarta (Solo) | 105 | 895 | 1.000 | 30 | 15 | 1.045 |
| **Total (5 Kelas)** | **Nusantara** | **525** | **4.475** | **5.000** | **150** | **75** | **5.225** |

### Proporsi Split Dataset

```text
Training     95.7%  ██████████████████████████████████████  5,000  (525 asli + 4,475 augmentasi)
Validation    2.9%  █                                         150  (100% citra asli tidak terlihat)
Testing       1.4%  ▌                                          75  (100% citra asli tidak terlihat)
```

![Distribusi Dataset BatikVision](results/dataset_distribution.png)

> Analisis lengkap eksplorasi data tersedia di [`pipeline/01_eda.py`](pipeline/01_eda.py) dan daftar manifest 5.225 berkas di [`results/split_manifest.csv`](results/split_manifest.csv).

---

## ⚙️ Preprocessing & Augmentasi Data

Pemisahan `train_original` (70%), `val` (20%), dan `test` (10%) dilakukan **sebelum augmentasi** agar tidak ada variasi citra yang bocor ke data validasi maupun uji.

```text
Dataset Asli 5 Motif Batik (750 citra, 150/kelas)
    ↓
Stratified Split Sebelum Augmentasi (70% Train Orig / 20% Val / 10% Test)
    ↓
EXIF Fix + RGB Conversion + Resize LANCZOS (224 × 224)
    ↓
Augmentasi Khusus Train (Rotasi ±30° border-safe, Horizontal Flip, Zoom 0.78–1.0×, Brightness 0.78–1.24×)
    ↓
Preprocessing Spesifik Arsitektur (utils/preprocessing.py)
    ↓
Training (5.000) / Validation (150) / Held-out Testing (75)
```

### Konfigurasi Preprocessing per Model

| Model | Normalisasi Input (`224×224×3`) | Augmentasi Training |
|---|---|---|
| **Custom CNN** | Rescaling linear ke rentang `[0, 1]` (`/ 255.0`) | Rotasi, Horizontal Flip, Zoom, Brightness (`5.000` citra) |
| **ResNet50 (Transfer)** | ImageNet Caffe (`RGB → BGR`, dikurangi `[103.939, 116.779, 123.68]`) | Rotasi, Horizontal Flip, Zoom, Brightness (`5.000` citra) |

![Sampel Citra Asli & Augmentasi](results/sample_augmentations.png)

> Detail pipeline prapemrosesan terdokumentasi di [`pipeline/02_preprocessing.py`](pipeline/02_preprocessing.py) dan [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py).

---

## 🏗️ Arsitektur Model Deep Learning

### 1️⃣ Model A — Custom CNN (*From Scratch*)

Model baseline yang mempelajari fitur visual motif batik langsung dari citra training tanpa bobot pretrained.

```text
Input (224 × 224 × 3) → Rescaling (1 / 255)
    ↓
Conv2D(32, 5×5, stride=2) → BatchNorm → ReLU → MaxPool(2×2)
    ↓
Conv2D(64, 3×3)           → BatchNorm → ReLU → MaxPool(2×2)
    ↓
Conv2D(128, 3×3)          → BatchNorm → ReLU → MaxPool(2×2)
    ↓
Conv2D(256, 3×3)          → BatchNorm → ReLU → MaxPool(2×2)
    ↓
GlobalAveragePooling2D
    ↓
Dropout(0.45) → Dense(128, ReLU, L2=1e-4) → Dropout(0.30)
    ↓
Dense(5, Softmax)
```

- **Parameter**: `424.933` (`4,94 MB`)
- **Pelatihan**: Optimizer **Adam** (`lr = 1e-3`), `SparseCategoricalCrossentropy`, `ReduceLROnPlateau`, `EarlyStopping(patience=6, restore_best_weights=True)` — berhenti di Epoch 20 dengan bobot terbaik dari Epoch 14.
- **Skrip Pipeline**: [`pipeline/03_custom_cnn.py`](pipeline/03_custom_cnn.py)

---

### 2️⃣ Model B — Transfer Learning ResNet50 (ImageNet)

Memanfaatkan *residual connections* dan representasi fitur hierarkis **ResNet50** pretrained pada ImageNet (`include_top=False`, `pooling='avg'`), diikuti *classification head* khusus 5 motif batik.

```text
Input (224 × 224 × 3) → ResNet50 ImageNet Preprocessing
    ↓
ResNet50 Backbone (ImageNet pretrained, frozen, include_top=False)
    ↓
GlobalAveragePooling2D → 2,048 fitur
    ↓
BatchNorm → Dropout(0.45) → Dense(256, ReLU, L2=2e-4)
    ↓
BatchNorm → Dropout(0.30) → Dense(5, Softmax)
```

- **Parameter**: `24.122.757` total (`530.437` trainable head; ukuran file `92,67 MB`).
- **Strategi Training**: Ekstraksi fitur 2.048-dim dari *frozen backbone*, pelatihan *head* dengan **Adam (`lr = 5e-4`)** & `CategoricalCrossentropy(label_smoothing=0.05)` selama 35 epoch (bobot terbaik Epoch 34), lalu digabung menjadi satu model end-to-end `models/batik_resnet50.keras`.
- **Skrip Pipeline**: [`pipeline/04_resnet50.py`](pipeline/04_resnet50.py)

---

## 📈 Perbandingan Kinerja & Efisiensi Model

### 🏆 Kinerja Klasifikasi (Test Set 75 Citra Asli & Holdout Gabungan 225 Citra Asli)

| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Validation Acc (150) | Holdout Gabungan (225) |
|---|---:|---:|---:|---:|---:|---:|
| Model A — Custom CNN | 93,33% | 0,9500 | 0,9333 | 0,9338 | 94,67% | 94,22% |
| **Model B — ResNet50 (Transfer)** | **100,00%** | **1,0000** | **1,0000** | **1,0000** | **98,67%** | **99,11%** |

```text
ResNet50 (Transfer)   ████████████████████████████████████████  100.00% Test | 99.11% Holdout (225)
Custom CNN            █████████████████████████████████████      93.33% Test | 94.22% Holdout (225)
```

![Perbandingan Metrik Evaluasi](results/model_performance_comparison.png)

### ⚡ Efisiensi Komputasi & Model Produksi (FP16 TFLite / LiteRT)

| Model | Total Parameter | Waktu Training (CPU) | Latensi Inferensi (`@tf.function`) | Ukuran `.keras` | Ukuran `.tflite` (FP16) | Akurasi Test (`.tflite`) |
|---|---:|---:|---:|---:|---:|---:|
| **Custom CNN** | **424.933** | 26,50 menit | **17,15 ms / citra** | **4,94 MB** | **0,82 MB** | **93,33%** (70/75) |
| **ResNet50 (Transfer)** | 24.122.757 | **8,19 menit** | 98,85 ms / citra | 92,67 MB | **45,91 MB** | **100,00%** (75/75) |

![Perbandingan Efisiensi Komputasi](results/model_efficiency_comparison.png)

### 📉 Kurva Training Accuracy & Loss serta Confusion Matrix

<details open>
<summary><strong>Model A — Custom CNN (Accuracy/Loss & Confusion Matrix)</strong></summary>

![Custom CNN Accuracy and Loss](results/cnn_accuracy_loss.png)
![Custom CNN Confusion Matrix](results/cnn_confusion_matrix.png)

</details>

<details open>
<summary><strong>Model B — Transfer Learning ResNet50 (Accuracy/Loss & Confusion Matrix)</strong></summary>

![ResNet50 Accuracy and Loss](results/resnet50_accuracy_loss.png)
![ResNet50 Confusion Matrix](results/resnet50_confusion_matrix.png)

</details>

<details>
<summary><strong>Perbandingan Side-by-Side (Accuracy, Loss & Confusion Matrix)</strong></summary>

![Training Accuracy Side by Side](results/training_accuracy.png)
![Training Loss Side by Side](results/training_loss.png)
![Confusion Matrices Side by Side](results/confusion_matrices_comparison.png)

</details>

---

## 🎯 Kinerja Detail per Kelas

Tabel berikut merangkum Precision, Recall, dan F1-Score tiap kelas pada **Test Set murni (75 citra asli, 15/kelas)** (sumber: [`results/cnn_classification_report.csv`](results/cnn_classification_report.csv) & [`results/resnet50_classification_report.csv`](results/resnet50_classification_report.csv)):

| Kelas Motif Batik | Support | Custom CNN (P / R / F1) | ResNet50 (P / R / F1) |
|---|---:|---:|---:|
| **Batik Kawung** | 15 | 1,0000 / 0,7333 / **0,8462** | 1,0000 / 1,0000 / **1,0000** |
| **Batik Megamendung** | 15 | 1,0000 / 1,0000 / **1,0000** | 1,0000 / 1,0000 / **1,0000** |
| **Batik Parang** | 15 | 0,7500 / 1,0000 / **0,8571** | 1,0000 / 1,0000 / **1,0000** |
| **Batik Sidomukti** | 15 | 1,0000 / 0,9333 / **0,9655** | 1,0000 / 1,0000 / **1,0000** |
| **Batik Truntum** | 15 | 1,0000 / 1,0000 / **1,0000** | 1,0000 / 1,0000 / **1,0000** |

---

## 🔍 Analisis Kesalahan (Error Analysis)

1. **Kesalahan pada Custom CNN (`5` dari `75` citra Test Set)**:
   - `4` citra **Batik Kawung** dan `1` citra **Batik Sidomukti** terprediksi sebagai **Batik Parang**.
   - **Penyebab**: Ketiga motif klasik keraton tersebut sama-sama didominasi palet cokelat sogan gelap–krem dan memiliki ritme garis geometris miring saat dirotasi. CNN dangkal dari nol lebih sensitif terhadap kemiripan warna & orientasi kasar.
   - Sebaliknya, **Batik Megamendung** (kontur awan biru/kontras) dan **Batik Truntum** (taburan bunga kecil merata) berhasil dikenali sempurna (`F1 = 1,0000`).
2. **Ketangguhan Transfer Learning ResNet50**:
   - Pada **Test Set (75 citra asli)**: **0 kesalahan (`100,00%`)**.
   - Pada **Validation Set (150 citra asli)**: hanya **2 kesalahan (`98,67%`)**, yakni 2 citra *Batik Parang* yang keliru terprediksi sebagai *Batik Truntum*.
   - Total pada **225 citra asli *holdout* gabungan**: **223/225 benar (`99,11%`)**, menunjukkan generalisasi kuat tanpa *overfitting*.

> Analisis lengkap tersedia di [`pipeline/05_evaluation.py`](pipeline/05_evaluation.py) dan [`results/model_comparison.csv`](results/model_comparison.csv).

---

## 🌐 Fitur Aplikasi Web AI (Flask — Tema Liquid Glass Nusantara)

- **Latar Belakang Hidup Nusantara & Tema Liquid Glass (Anti-Slop Poppins)**: Latar ilustrasi Candi & Pohon Beringin yang tajam dipadukan animasi awan bergerak, kawanan burung terbang, daun beringin melayang, efek **Parallax**, **Pinned Storytelling Section**, dan **Horizontal Scroll Gallery** berbalut panel *Light Liquid Glass*.
- **10 Interaksi UI/UX Modern**: *Magnetic Button, Spotlight Card, 3D Tilt Card, Scroll Reveal, Sticky Header* dengan *progress bar*, *Hover Feedback*, *Dropdown Menu*, *Custom Liquid Gold Cursor*, *Smooth Scrolling*, dan *Back to Top Button* bercincin progres.
- **Upload Gambar & Kamera Langsung**: Drag-and-drop berkas `.jpg`/`.jpeg`/`.png`/`.webp` (maks. 10 MB) atau tangkap foto kain batik langsung melalui kamera perangkat.
- **3 Mode Inferensi Model & Peringatan *Low-Confidence***:
  - `Transfer Learning ResNet50` *(Direkomendasikan — default)*
  - `Custom CNN` *(Ringan & ultra-cepat)*
  - `Bandingkan Kedua Model (Side-by-Side)` — menampilkan prediksi kedua model berdampingan beserta status kesepakatan, latensi inferensi, riwayat sesi, dan peringatan otomatis bila keyakinan `< 65%`.
- **Informasi Budaya, Kuis Interaktif & Galeri**: Menampilkan nama motif, persentase akurasi prediksi, **asal daerah**, **filosofi budaya**, **ciri visual khas**, **penggunaan tradisional**, bar distribusi probabilitas 5 kelas, **Kuis Tebak Motif Batik**, galeri horizontal interaktif, serta dashboard grafik evaluasi dengan *lightbox zoom*.

---

## 🚀 Instalasi & Penggunaan

### 1. Clone Repositori (dengan Git LFS)
```bash
git lfs install
git clone https://github.com/farrellfa/batikvision.git
cd batikvision
```

### 2. Instalasi Dependensi (`pip` atau `PDM`)
```bash
# Opsi A: pip + venv
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# Opsi B: PDM (Python Dependency Manager)
pdm install
```

### 3. Pelatihan & Evaluasi Model (Custom CNN & ResNet50)
```bash
# Lihat ringkasan arsitektur & metrik evaluasi tersimpan
python train_model.py --summary

# Latih ulang kedua model dari awal (Custom CNN + Transfer Learning ResNet50)
python train_model.py --model all --export-tflite
```

### 4. Menjalankan Aplikasi Web Flask
```bash
python app.py
```
Buka browser pada **`http://localhost:7860`**.

### 5. Verifikasi Otomatis Endpoint Flask
```bash
python scripts/test_flask_app.py
```

### 6. Menjalankan via Docker (Produksi / Render.com)
```bash
docker build -t batikvision .
docker run -p 10000:10000 batikvision
```

---

## 🔗 Tautan Demo Langsung & Repositori

- **Live Web App (Online 24 Jam — PythonAnywhere)**: [https://fafarrel.pythonanywhere.com](https://fafarrel.pythonanywhere.com) *(Aplikasi Web AI Flask aktif permanen dengan kedua model Deep Learning Custom CNN & Transfer Learning ResNet50)*
- **Repositori GitHub**: [https://github.com/farrellfa/batikvision](https://github.com/farrellfa/batikvision)

---

## 📁 Struktur Repositori

```text
batikvision/
├── LICENSE                                  # Lisensi MIT
├── README.md                                # Dokumentasi lengkap proyek
├── Dockerfile                               # Container produksi Flask + LiteRT (Render Free Tier)
├── render.yaml                              # Blueprint konfigurasi deploy Render.com
├── .dockerignore                            # Pengecualian file non-produksi saat build Docker
├── requirements.txt                         # Dependensi lengkap Python (training & lokal)
├── requirements-prod.txt                    # Dependensi ringan produksi (Flask + LiteRT)
├── pyproject.toml                           # Konfigurasi proyek & PDM
├── .gitignore                               # Pengecualian cache & raw dataset lokal
├── .gitattributes                           # Pelacakan Git LFS untuk file .keras & .h5
├── app.py                                   # Backend Flask (/api/predict, /api/metrics, /health)
├── train_model.py                           # Skrip utama pelatihan & evaluasi Custom CNN + ResNet50
├── data/
│   ├── batik_metadata.json                  # Pengetahuan 5 motif (asal daerah, filosofi, ciri visual)
│   └── dataset_summary.json                 # Statistik ringkas 5.225 citra
├── models/
│   ├── class_names.json                     # Pemetaan indeks 5 kelas target
│   ├── evaluation_results.json              # Hasil evaluasi terpadu (JSON)
│   ├── batik_custom_cnn.keras               # Model A terlatih Keras (4,94 MB)
│   ├── batik_custom_cnn.tflite              # Model A produksi FP16 LiteRT (0,82 MB)
│   ├── batik_resnet50.keras                 # Model B terlatih Keras (92,67 MB)
│   └── batik_resnet50.tflite                # Model B produksi FP16 LiteRT (45,91 MB)
├── pipeline/
│   ├── 01_eda.py                            # Exploratory Data Analysis & keseimbangan dataset
│   ├── 02_preprocessing.py                  # Verifikasi & eksekusi split + augmentasi 5.225 citra
│   ├── 03_custom_cnn.py                     # Arsitektur, pelatihan & evaluasi Model A (Custom CNN)
│   ├── 04_resnet50.py                       # Arsitektur, pelatihan & evaluasi Model B (ResNet50)
│   └── 05_evaluation.py                     # Perbandingan komprehensif, error analysis & uji inferensi
├── results/
│   ├── best_model.json                      # Metadata model terbaik (ResNet50)
│   ├── split_manifest.csv                   # Manifest 5.225 citra (train/val/test)
│   ├── model_comparison.csv                 # Tabel perbandingan metrik & efisiensi
│   ├── cnn_summary.json                     # Ringkasan evaluasi Custom CNN
│   ├── cnn_history.csv                      # Log akurasi & loss per epoch (CNN)
│   ├── cnn_classification_report.csv        # Laporan precision/recall/F1 per kelas (CNN)
│   ├── cnn_accuracy_loss.png                # Grafik accuracy & loss Custom CNN
│   ├── cnn_confusion_matrix.png             # Confusion matrix Custom CNN
│   ├── resnet50_summary.json                # Ringkasan evaluasi ResNet50
│   ├── resnet50_history.csv                 # Log akurasi & loss per epoch (ResNet50)
│   ├── resnet50_classification_report.csv   # Laporan precision/recall/F1 per kelas (ResNet50)
│   ├── resnet50_accuracy_loss.png           # Grafik accuracy & loss ResNet50
│   ├── resnet50_confusion_matrix.png        # Confusion matrix ResNet50
│   ├── model_performance_comparison.png     # Grafik perbandingan akurasi/precision/recall/F1
│   ├── model_efficiency_comparison.png      # Grafik perbandingan waktu, latensi & ukuran model
│   ├── dataset_distribution.png             # Grafik distribusi 5.225 citra
│   └── sample_augmentations.png             # Grid sampel citra asli vs augmentasi
├── scripts/
│   ├── prepare_dataset.py                   # Skrip preprocessing & augmentasi dataset
│   ├── train_models.py                      # Skrip pelatihan & evaluasi kedua model
│   ├── export_tflite.py                     # Konversi FP16 TFLite & verifikasi akurasi test set
│   └── test_flask_app.py                    # Pengujian otomatis end-to-end aplikasi Flask
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py                     # Modul preprocessing bersama (training & inferensi)
│   └── model_architectures.py               # Definisi arsitektur Custom CNN & ResNet50
├── templates/
│   └── index.html                           # Antarmuka Web AI BatikVision
├── static/
│   ├── css/style.css                        # Desain Light Liquid Glass Nusantara (100% Poppins)
│   ├── images/nusantara_bg.jpg              # Latar ilustrasi Candi & Pohon Beringin
│   ├── js/nusantara_bg.js                   # Kanvas hidup (awan, burung, daun beringin, parallax)
│   ├── js/app.js                            # Interaksi AI, kamera, kuis, modal & efek scroll
│   ├── plots/                               # Salinan grafik evaluasi yang dilayani oleh Flask
│   └── samples/                             # 5 citra asli Test Set untuk demo instan
└── docs/
    ├── DEPLOY_RENDER.md                     # Panduan deploy gratis ke Render.com (tanpa kartu kredit)
    └── PANDUAN_PRESENTASI_ASISTEN.md        # Panduan tanya jawab & presentasi ujian akhir
```

---

## 🛠️ Teknologi yang Digunakan

- **Deep Learning & Evaluasi**: TensorFlow, Keras, Scikit-learn, NumPy, Pandas, Pillow
- **Visualisasi**: Matplotlib
- **Web Backend & Deployment**: Flask, Gunicorn, Docker, HTML5, CSS3, JavaScript (ES6)
- **Lingkungan Pengembangan**: Python 3.10+, PDM, Visual Studio Code, Git LFS

---

## 🔮 Pengembangan Selanjutnya

1. **Perluasan Kelas Motif Nusantara**: Menambah cakupan ke 20+ motif batik tradisional Indonesia (Sekar Jagad, Betawi, Dayak, Jlamprang, Singa Barong, Wahyu Tumurun, dll.).
2. **Deteksi *Out-of-Distribution* & Kalibrasi Keyakinan**: Menambahkan ambang batas keyakinan (*low-confidence alert*) dan *temperature scaling* untuk foto non-batik atau buram.
3. **Fine-Tuning Backbone & Eksplorasi Arsitektur Ringan**: Membandingkan *fine-tuning* blok `conv5_block3` ResNet50 dengan arsitektur efisien seperti MobileNetV3 / EfficientNetB0 untuk perangkat seluler.
4. **Segmentasi Area Kain & Grad-CAM**: Menampilkan *heatmap* Grad-CAM agar pengguna melihat bagian motif yang menjadi dasar keputusan model.

---

## 📚 Referensi

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- TensorFlow & Keras Applications Documentation — [https://www.tensorflow.org/](https://www.tensorflow.org/)
- Flask Web Framework Documentation — [https://flask.palletsprojects.com/](https://flask.palletsprojects.com/)
- Scikit-learn Model Evaluation Documentation — [https://scikit-learn.org/](https://scikit-learn.org/)
- UNESCO Intangible Cultural Heritage — *Indonesian Batik* (2009)

---

## 🙏 Ucapan Terima Kasih

- Pengelola dataset citra motif batik Nusantara (Kaggle / Roboflow) atas ketersediaan data penelitian budaya Indonesia.
- **TensorFlow, Keras, dan Google AI Edge LiteRT** untuk kerangka Deep Learning, bobot pretrained ImageNet, serta runtime inferensi ringan.
- **Flask** dan ekosistem Python open-source untuk pengembangan aplikasi web AI yang cepat dan fleksibel.
- Mata kuliah **Praktikum Pembelajaran Mesin** dan **Laboratorium Informatika — Universitas Muhammadiyah Malang (UMM)**.

---

## 👨‍💻 Identitas Pengembang, Kontak & Lisensi

- **Pengembang**: **Muh. Farrell Fawwaz Annaufal** (`202510370110283`) — GitHub: [@farrellfa](https://github.com/farrellfa)
- **Live Web App**: [https://fafarrel.pythonanywhere.com](https://fafarrel.pythonanywhere.com)
- **Repositori**: [https://github.com/farrellfa/batikvision](https://github.com/farrellfa/batikvision)
- **Mata Kuliah**: Praktikum Pembelajaran Mesin — Ujian Akhir Praktikum (UAP)
- **Institusi**: Laboratorium Informatika, Universitas Muhammadiyah Malang
- **Lisensi**: Kode sumber proyek dilisensikan di bawah **MIT License** — lihat [`LICENSE`](LICENSE).

---

<div align="center">
  <h3>⭐ Beri bintang (Star) pada repositori ini jika proyek BatikVision bermanfaat!</h3>
  <p>Dibuat untuk Ujian Akhir Praktikum Pembelajaran Mesin — Universitas Muhammadiyah Malang.</p>
</div>

---

## 📊 Statistik Singkat

<div align="center">

| Metrik | Nilai |
|---|---|
| Akurasi Test Terbaik (75 citra asli) | **100,00%** (ResNet50) |
| Akurasi Validation Terbaik (150 citra asli) | **98,67%** (ResNet50) |
| Akurasi Holdout Gabungan (225 citra asli) | **99,11%** (ResNet50) |
| Macro F1-Score Test Terbaik | **1,0000** (ResNet50) |
| Jumlah Model Dibandingkan | 2 (Custom CNN & Transfer Learning ResNet50) |
| Jumlah Kelas Motif | 5 Motif Klasik Nusantara |
| Total Dataset | 5.225 citra (`224×224` RGB, 0 duplikat lintas split) |
| Latensi Inferensi Tercepat (CPU) | **17,15 ms/citra** (Custom CNN) |
| Model Terkecil | **4,94 MB** (`.keras`) / **0,82 MB** (`.tflite` FP16) |
| Waktu Training Tercepat | **8,19 menit** (ResNet50 Feature Extraction + Head) |

</div>

---

**Terakhir Diperbarui:** Desember 2026
