# Sistem Pengenalan Angka SIBI (0–9) Real-Time Menggunakan Landmark MLP dan ROI CNN
Suci Yanti
Achmad Rizki Fachrudin

Proyek ini merupakan implementasi sistem klasifikasi bahasa isyarat angka **Sistem Isyarat Bahasa Indonesia (SIBI) 0–9** secara *real-time* menggunakan webcam. Sistem ini membandingkan dua arsitektur *deep learning* berbasis **PyTorch** dan **MediaPipe Hands**:

1. **Landmark MLP (`mlp_landmarks.pth`)**: Klasifikasi berbasis 63 fitur koordinat geometris (21 titik *hand landmarks* $\times$ 3 sumbu `x, y, z`) yang telah dinormalisasi terhadap posisi pergelangan tangan (*wrist*) dan skala ukuran tangan.
2. **ROI Image CNN (`cnn_roi.pth`)**: Klasifikasi berbasis citra potongan area tangan (*Region of Interest* / ROI) yang telah ditingkatkan kontrasnya (CLAHE) dan diubah ukurannya menjadi `64×64` piksel.

---

## 1. Struktur Direktori Proyek

```text
.
├── data/
│   └── processed/
│       ├── train.csv                  # Data latih (70% / 9.235 sampel)
│       ├── val.csv                    # Data validasi (15% / 1.979 sampel)
│       └── test.csv                   # Data uji akhir (15% / 1.980 sampel)
├── models/
│   ├── scaler.pkl                     # StandardScaler untuk 63 fitur landmark MLP
│   ├── mlp_landmarks.pth              # Bobot model terlatih Landmark MLP
│   ├── cnn_roi.pth                    # Bobot model terlatih ROI CNN
│   ├── confusion_matrix_mlp_val.png   # Grafik Confusion Matrix MLP (Validasi)
│   ├── confusion_matrix_mlp.png       # Grafik Confusion Matrix MLP (Uji Akhir)
│   ├── confusion_matrix_cnn_val.png   # Grafik Confusion Matrix CNN (Validasi)
│   └── confusion_matrix_cnn.png       # Grafik Confusion Matrix CNN (Uji Akhir)
├── debug_roi/                         # Output tangkapan gambar ROI untuk debugging
├── preprocessing.py                   # Pipeline ekstraksi landmark, normalisasi, & enhance ROI
├── train_sibi.py                      # Definisi arsitektur model & skrip pelatihan (training)
├── evaluate.py                        # Skrip pengujian akhir & pembuatan confusion matrix
├── webcam.py                          # Aplikasi deteksi real-time via webcam (Dual-Mode)
├── save_roi_debug.py                  # Modul utilitas penyimpanan sampel ROI saat live
├── prediction_guard.py                # Modul smoothing prediksi antar-frame
└── README.md                          # Dokumentasi proyek
```

---

## 2. Dataset & Pembagian Data

Dataset berjumlah total **13.194 sampel** untuk 10 kelas angka (`0` hingga `9`), yang menggabungkan dataset publik (`kaggle`) dan dataset perekaman mandiri (`mandiri`). Data dibagi secara proporsional dengan rasio **70% : 15% : 15%**:

* **Data Latih (`train.csv`)**: 9.235 sampel (digunakan untuk melatih bobot model).
* **Data Validasi (`val.csv`)**: 1.979 sampel (~195–198 sampel per kelas, digunakan untuk memantau performa dan *hyperparameter* selama *training*).
* **Data Uji (`test.csv`)**: 1.980 sampel (~198 sampel per kelas, digunakan untuk evaluasi akhir yang benar-benar terpisah).

---

## 3. Instalasi & Persiapan Lingkungan

Proyek ini berjalan pada **Python 3.12**. Instal seluruh dependensi yang diperlukan melalui terminal/PowerShell:

```bash
pip install torch torchvision opencv-python mediapipe scikit-learn pandas numpy matplotlib joblib
```

> **Catatan Teknis Kompatibilitas (`protobuf` & `mediapipe`):**
> Pada Python 3.12 dengan versi `protobuf` 5.x/6.x, sering terjadi konflik *import* antara `mediapipe.solutions` dan `tensorflow`. File `preprocessing.py` telah dilengkapi dengan *compatibility patch* (`MessageFactory` & *module stubs*) sehingga sistem dapat berjalan langsung tanpa harus menurunkan versi (*downgrade*) pustaka sistem.

---

## 4. Panduan Cara Pakai (Step-by-Step)

### Tahap 1: Pelatihan Model (*Training*)
Jika ingin melatih ulang model dari awal menggunakan `train.csv` dan `val.csv`:
```bash
python train_sibi.py
```
*Output:* Model terbaik akan disimpan sebagai `models/mlp_landmarks.pth`, `models/cnn_roi.pth`, dan `models/scaler.pkl`, beserta grafik evaluasi validasi (`*_val.png`).

### Tahap 2: Evaluasi Akhir & Pembuatan Confusion Matrix
Untuk menguji performa akhir kedua model pada data uji yang belum pernah dilihat sebelumnya (`test.csv`):
```bash
python evaluate.py
```
*Output:* Menampilkan metrik *Accuracy*, *Precision*, *Recall*, dan *Macro F1-Score* di terminal, serta menyimpan gambar matriks evaluasi akhir ke folder `models/`.

### Tahap 3: Menjalankan Aplikasi Webcam (*Real-Time*)
Untuk memulai deteksi gestur angka secara langsung melalui kamera:
```bash
python webcam.py
```

**Daftar Kontrol Keyboard Saat Kamera Aktif:**
* **`m`**: Berpindah mode deteksi secara langsung antara **MLP** (Landmark) dan **CNN** (ROI Image).
* **`r`**: Menyimpan sampel potongan gambar tangan saat itu ke folder `debug_roi/` (menghasilkan `roi_raw`, `roi_enh`, dan `roi_64x64`) untuk keperluan inspeksi visual.
* **`s`**: Mengambil *screenshot* layar penuh jendela aplikasi.
* **`q` atau `ESC`**: Menutup kamera dan menghentikan program.

---

## 5. Penjelasan Output Confusion Matrix

Di dalam folder `models/`, terdapat **4 file gambar Confusion Matrix** yang mewakili kombinasi 2 jenis model dan 2 set data evaluasi:

1. **`models/confusion_matrix_mlp_val.png`**
   * **Isi:** Hasil prediksi model **MLP** terhadap data validasi (`val.csv`). Digunakan untuk memastikan model tidak mengalami *overfitting* selama proses pelatihan.
2. **`models/confusion_matrix_mlp.png`**
   * **Isi:** Hasil evaluasi akhir model **MLP** terhadap data uji (`test.csv`). Menunjukkan distribusi ketepatan prediksi per angka `0–9` secara objektif.
3. **`models/confusion_matrix_cnn_val.png`**
   * **Isi:** Hasil prediksi model **CNN** terhadap data validasi (`val.csv`) dengan ~197 sampel per kelas.
4. **`models/confusion_matrix_cnn.png`**
   * **Isi:** Hasil evaluasi akhir model **CNN** terhadap data uji (`test.csv`).

**Cara Membaca Grafik:**
* **Sumbu Vertikal (*True Label*):** Angka SIBI yang sebenarnya diperagakan.
* **Sumbu Horizontal (*Predicted Label*):** Angka yang ditebak oleh model.
* **Diagonal Utama (Kiri Atas ke Kanan Bawah):** Menunjukkan jumlah tebakan yang **benar**. Semakin pekat warna dan tinggi angka pada diagonal utama, semakin akurat model tersebut. Angka di luar diagonal menunjukkan kelas mana yang paling sering tertukar (misalnya gestur `1`, `2`, dan `3` yang memiliki bentuk jari berdekatan).

---

## 6. Analisis Teknis: Perbandingan MLP vs. CNN

Dalam pengujian *real-time* menggunakan webcam, **Landmark MLP terbukti jauh lebih akurat dan stabil dibandingkan ROI CNN**. Berikut adalah penjelasan teknisnya:

| Parameter | Landmark MLP (63 Fitur) | ROI Image CNN (`64×64` Piksel) |
| :--- | :--- | :--- |
| **Jenis Input** | Koordinat numerik 21 sendi tangan `(x, y, z)` | Citra RGB potongan area tangan (*bounding box*) |
| **Pengaruh Latar Belakang** | **Kebal (Invarian)** — *background* diabaikan total oleh MediaPipe | **Sangat Terpengaruh** — tekstur latar, bayangan, dan baju ikut masuk ke kotak ROI |
| **Pengaruh Jarak & Posisi** | **Stabil** — koordinat sudah dinormalisasi terhadap *wrist* dan skala telapak | **Sensitif** — perubahan jarak atau kemiringan tangan mengubah proporsi piksel |
| **Akurasi Gestur Mirip** | **Tinggi** — sudut tekukan sendi terukur presisi | **Fluktuatif** — detail sela jari pada gestur `1, 2, 3` dan sudut jari `9` mudah kabur saat diperkecil ke `64×64` |

### Solusi Peningkatan Stabilitas yang Diterapkan
Untuk mengatasi fluktuasi prediksi saat kondisi pencahayaan webcam berubah atau tangan bergerak cepat:
1. **Temporal Smoothing (`prediction_guard.py`):** Sistem menghitung rata-rata probabilitas (*moving average*) dari beberapa *frame* terakhir sebelum menampilkan angka ke layar, sehingga prediksi tidak berkedip-kedip.
2. **Confidence Gating:** Prediksi dengan tingkat keyakinan di bawah ambang batas (*threshold*) akan ditahan sebagai status *Uncertain* guna mencegah salah baca pada transisi gerakan tangan.
3. **Inspeksi ROI (`save_roi_debug.py`):** Memungkinkan verifikasi keseragaman kontras CLAHE antara data latih dan tangkapan kamera *live*.

---

## 7. Informasi Akademik

* **Mata Kuliah**: Computer Vision (Semester 5)
* **Dosen Pengampu**: Dr. Aris Nasuha S.Si., M.T.
* **Program Studi**: D4 Elektronika — Fakultas Vokasi

## 8. informasi dataset
* Link Kaggle: https://www.kaggle.com/datasets/muhammadrizkiramadan/dataset-bahasa-isyarat-statis-bisindo
