# 🚀 Panduan Deploy BatikVision Online Gratis (Render.com — Tanpa Kartu Kredit)

Panduan ini membuatkan **link web publik** (contoh: `https://batikvision.onrender.com`) yang bisa langsung diklik dan dibuka dari laptop atau HP siapa saja (dosen, asisten praktikum, maupun teman), **100% gratis tanpa kartu kredit**.

> **Kenapa sangat ringan & lancar di Render Free (512 MB RAM)?**
> Kedua model BatikVision sudah dikonversi ke format **FP16 TFLite** (`batik_custom_cnn.tflite` = **0,82 MB** & `batik_resnet50.tflite` = **45,91 MB**) dan dijalankan memakai **Google AI Edge LiteRT (`ai-edge-litert`)** dengan **0% penurunan akurasi** (Test Accuracy tetap **93,33%** untuk Custom CNN dan **100,00%** untuk ResNet50).

---

## Langkah 1 — Upload Proyek ke GitHub (Sekaligus Syarat UAP)

1. Buka [https://github.com/new](https://github.com/new) dan login ke akun GitHub Anda.
2. Isi:
   - **Repository name**: `batikvision`
   - **Visibility**: pilih **Public**
   - Jangan centang *Add a README* / *.gitignore* (semua sudah ada di folder proyek).
3. Klik **Create repository**, lalu salin URL repositori Anda (misal: `https://github.com/farrellfa/batikvision.git`).
4. Buka **Windows PowerShell**, jalankan perintah berikut satu blok:

```powershell
cd C:\Users\LENOVO\.gemini\antigravity\scratch\batikvision
git lfs install
git init -b main
git add .
git commit -m "Initial release: BatikVision Deep Learning Flask Web App"
git remote add origin https://github.com/<USERNAME_GITHUB>/batikvision.git
git push -u origin main
```

*(Ganti `<USERNAME_GITHUB>` dengan username GitHub Anda. Jika diminta login GitHub, klik **Sign in with your browser** pada jendela popup Git Credential Manager.)*

---

## Langkah 2 — Deploy Gratis di Render.com (3 Klik, Tanpa Kartu Kredit)

1. Buka [https://dashboard.render.com](https://dashboard.render.com).
2. Klik **Get Started / Sign in with GitHub** → izinkan koneksi ke akun GitHub Anda.
3. Di dashboard Render, klik tombol **New +** (kanan atas) → pilih **Web Service**.
4. Pilih repositori **`batikvision`** dari daftar GitHub Anda lalu klik **Connect**.
5. Pastikan pengaturan berikut:
   - **Name**: `batikvision` *(ini menjadi alamat link Anda: `https://batikvision.onrender.com`)*
   - **Language / Runtime**: **Docker** *(Render otomatis mendeteksi `Dockerfile` di root repo)*
   - **Region**: **Singapore** *(paling dekat dengan Indonesia)*
   - **Instance Type**: **Free ($0/month)**
6. Klik tombol biru **Deploy Web Service** (atau **Create Web Service**).

---

## Langkah 3 — Tunggu Build (~2–3 Menit) & Bagikan Link!

- Anda akan melihat log build Docker berjalan otomatis (menginstal `flask`, `gunicorn`, `ai-edge-litert`, lalu memverifikasi kedua model `.tflite`).
- Saat status berubah menjadi **Live** (hijau), klik tautan di bagian atas halaman Render:
  **`https://batikvision.onrender.com`** (atau nama unik yang Anda pilih).
- Link tersebut langsung bisa dibuka siapa saja dari laptop/HP tanpa perlu instalasi apa pun!

---

## Catatan Penting untuk Presentasi / Demo UAP

- **Cold Start Free Tier**: Pada paket gratis Render, server otomatis "tidur" (*spin down*) jika tidak ada pengunjung selama **15 menit**. Saat pertama kali dibuka setelah tidur, halaman butuh waktu **~30–50 detik** untuk bangun kembali, setelah itu semua prediksi langsung cepat.
- **Tips Demo Ujian**: Buka link web Anda **2 menit sebelum giliran presentasi** agar server sudah dalam keadaan hangat (*awake*) saat asisten praktikum / dosen mengujinya.
- **Verifikasi Kesehatan Server**: Anda juga bisa mengecek status backend lewat `https://<nama-app>.onrender.com/health`.
