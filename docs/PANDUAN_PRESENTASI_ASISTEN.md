# Panduan Presentasi & Tanya Jawab Asisten — BatikVision

Dokumen ini disusun khusus untuk membantu memaksimalkan dua komponen penilaian terbesar pada **Modul Ujian Akhir Pembelajaran Mesin UMM**:
- **Penjelasan Hasil Analisis Model (Bobot 20%)**
- **Ketepatan dalam Menjawab Pertanyaan Asisten (Bobot 20%)**

---

## 1. Ringkasan Cepat Proyek (Elevator Pitch 60 Detik)

> "Proyek saya adalah **BatikVision**, aplikasi AI berbasis web Flask bertema **Culture (Kebudayaan)** untuk mengklasifikasikan **5 motif batik klasik Indonesia** — *Kawung, Megamendung, Parang, Sidomukti, dan Truntum* — sekaligus menampilkan **asal daerah dan filosofi budayanya**.
>
> Dari 750 citra asli (150 per kelas), saya memisahkan dulu *train* (70%), *validation* (20%), dan *test* (10%) secara ketat sebelum augmentasi agar tidak terjadi *data leakage*, lalu melakukan augmentasi rotasi, *horizontal flip*, *zoom*, dan *brightness* khusus pada *train* hingga total dataset mencapai **5.225 citra RGB `224×224`**.
>
> Saya membandingkan dua model Deep Learning: **Custom CNN** (*from scratch*, 424.933 parameter) yang meraih **Test Accuracy 93,33% (Macro F1: 0,9338)**, dan **Transfer Learning ResNet50** (backbone ImageNet + Global Average Pooling + Dense + Softmax) yang meraih **Test Accuracy 100,00% (Macro F1: 1,0000)** serta **99,11%** pada 225 citra asli *holdout* gabungan (*val + test*). Seluruh sistem sudah dideploy dengan **Flask**."

---

## 2. Daftar Pertanyaan yang Sering Ditanyakan Asisten & Jawabannya

### Q1: Dari mana sumber dataset-nya dan bagaimana cara mencapai 5.000+ citra?
- **Jawaban**: Dataset berasal dari kumpulan citra motif batik Nusantara (Roboflow/Kaggle — `dataset_batik_fix`). Untuk 5 kelas target terdapat **750 citra asli** (150/kelas). Sesuai **Modul halaman 4 poin 2a**, jika data asli belum mencapai 5.000, diperbolehkan menggunakan **teknik augmentasi data**.
- Split dilakukan **sebelum augmentasi**:
  - `train`: 105 asli/kelas → diaugmentasi (Rotasi `±30°` *border-safe*, Horizontal Flip, Zoom `0.78–1.0×`, Brightness `0.78–1.24×`) menjadi **1.000/kelas = 5.000 citra**.
  - `val`: **30 citra asli/kelas = 150 citra** (tanpa augmentasi).
  - `test`: **15 citra asli/kelas = 75 citra** (tanpa augmentasi).
  - **Total = 5.225 citra**, dan hasil verifikasi hash MD5 memastikan **0 duplikat lintas split** (*zero data leakage*).

### Q2: Kenapa augmentasi tidak boleh dilakukan sebelum split `train/val/test`?
- **Jawaban**: Jika augmentasi dilakukan sebelum split, versi rotasi/flip dari gambar yang sama bisa masuk ke `train` sekaligus ke `test`. Akibatnya terjadi **data leakage** dan akurasi test menjadi menipu (*artificially inflated*). Pada BatikVision, `val` (150) dan `test` (75) dipisahkan murni dari citra asli terlebih dahulu.

### Q3: Mengapa hasil Transfer Learning ResNet50 jauh mengungguli Custom CNN?
- **Jawaban**:
  1. **Custom CNN** (424.933 parameter) belajar ekstraksi fitur dari nol (*random initialization*) hanya dari 525 gambar sumber unik (meski diperkaya augmentasi ke 5.000).
  2. **ResNet50** sudah terlatih pada jutaan gambar **ImageNet** (1.000 kelas) dengan arsitektur **Residual Learning (*skip connections*)** yang mengatasi *vanishing gradient* pada jaringan sangat dalam (50 layer). Representasi tekstur, tepi (*edges*), lengkungan, dan pola geometris berulang yang sudah dikuasai backbone ResNet50 sangat cocok untuk membedakan detail ornamen batik.

### Q4: Pada Confusion Matrix Custom CNN, kenapa ada kesalahan di kelas Kawung dan Sidomukti?
- **Jawaban**: Pada Test Set (75 citra), Custom CNN mencatat **5 kesalahan**: **4 citra Batik Kawung** dan **1 citra Batik Sidomukti** terprediksi sebagai **Batik Parang**, sementara *Megamendung* (15/15) dan *Truntum* (15/15) benar sempurna.
  - Penyebabnya secara visual sangat masuk akal: *Kawung*, *Sidomukti*, dan *Parang* sama-sama didominasi **palet warna sogan cokelat tua–krem** dan memiliki garis geometris yang tampak diagonal ketika dirotasi. Custom CNN dangkal lebih sensitif pada warna & orientasi kasar, sedangkan **ResNet50** mampu menangkap struktur halus tiap motif (bulatan aren Kawung vs ornamen belah ketupat Sidomukti vs gelombang huruf "S" Parang) sehingga seluruh kesalahan tersebut hilang.

### Q5: Akurasi Test ResNet50 mencapai 100% — apakah model mengalami overfitting?
- **Jawaban**: Tidak. Indikatornya ada tiga:
  1. Kurva **Training Loss** dan **Validation Loss** sama-sama turun stabil tanpa divergen hingga epoch ke-34 (dibantu `Dropout 0.45/0.30`, `BatchNormalization`, `L2 Regularization`, dan `Label Smoothing 0.05`).
  2. Pada **Validation Set (150 citra asli)** akurasinya **98,67%** (148/150 benar — hanya 2 citra Parang terprediksi Truntum), dan pada **Test Set (75 citra asli)** **100,00%** (75/75 benar). Secara keseluruhan pada **225 citra asli yang belum pernah dilihat model**, akurasi gabungan (*holdout*) mencapai **99,11%** (`223/225`).
  3. Verifikasi MD5 membuktikan `0` duplikat antara `train`, `val`, dan `test`.

### Q6: Apa perbedaan preprocessing untuk Custom CNN dan ResNet50?
- **Jawaban**: Kedua model memakai input `224×224×3` RGB.
  - **Custom CNN**: normalisasi piksel linear ke rentang `[0, 1]` dengan pembagian `/ 255.0`.
  - **ResNet50**: mengikuti konvensi *Caffe* bawaan bobot ImageNet Keras (`RGB → BGR` lalu pengurangan rata-rata kanal `[103.939, 116.779, 123.68]`). Kesamaan preprocessing antara training dan inferensi Flask dijaga lewat satu modul bersama `utils/preprocessing.py`.

### Q7: Apa fungsi Global Average Pooling (GAP), Dropout, Optimizer Adam, dan Softmax?
- **Global Average Pooling (GAP)**: Merata-ratakan setiap *feature map* spasial menjadi satu skalar (mengubah `7×7×2048` menjadi vektor `2048`). Jauh lebih hemat parameter daripada `Flatten()` sehingga menekan *overfitting*.
- **Dropout**: Mematikan sebagian neuron secara acak saat training (`45%` & `30%`) agar jaringan tidak bergantung pada satu jalur fitur saja.
- **Optimizer Adam**: Menggabungkan *momentum* dan *adaptive learning rate* per parameter (RMSProp) sehingga konvergensi lebih cepat dan stabil, diperkuat `ReduceLROnPlateau` dan `EarlyStopping`.
- **Softmax**: Mengubah skor mentah (*logits*) 5 kelas menjadi distribusi probabilitas positif yang berjumlah tepat `1,0` (100%) sehingga bisa ditampilkan sebagai persentase keyakinan prediksi di web Flask.

---

## 3. Alur Demo Live di Depan Asisten
1. Tunjukkan **Hero KPI** di halaman utama BatikVision (total 5.225 citra, 5 kelas, akurasi asli Custom CNN & ResNet50).
2. Pilih mode **"Bandingkan Kedua Model (Side-by-Side)"**.
3. Klik salah satu **Sampel Uji Instan** atau unggah gambar batik `.jpg`/`.png` dari laptop.
4. Tunjukkan hasil prediksi kedua model berdampingan (nama motif, persentase keyakinan, waktu inferensi, asal daerah, filosofi budaya, ciri visual, dan bar distribusi probabilitas 5 kelas).
5. Gulir ke bagian **Evaluasi & Perbandingan Model** untuk menampilkan tabel metrik serta klik tab grafik *Training Accuracy*, *Training Loss*, *Confusion Matrix*, dan *Sampel Augmentasi*.
6. Buka repositori **GitHub** (`https://github.com/farrellfa/batikvision` — `README.md` + `train_model.py` + `pipeline/01_eda.py` s.d. `05_evaluation.py`) dan tautan **Live Web App** permanen (`https://fafarrel.pythonanywhere.com`).
