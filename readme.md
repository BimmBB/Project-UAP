# 🏨 Sistem Klasifikasi Pembatalan Booking Hotel (Machine Learning)

Aplikasi ini memprediksi apakah booking hotel **akan dibatalkan** (`is_canceled = 1`) atau **tidak** (`is_canceled = 0`) menggunakan 3 model tabular:
- **MLP_OHE** (Neural Network + One-Hot Encoding)
- **TabNet**
- **FTTransformer**

Project ini juga menyediakan **dashboard Streamlit** untuk melakukan prediksi dan melihat ringkasan evaluasi model.

---

## 📌 Deskripsi Sistem
Sistem dibangun untuk:
- Memprediksi pembatalan booking hotel berdasarkan fitur-fitur booking 
- Membandingkan performa 3 pendekatan model tabular modern.
- Menyediakan aplikasi web interaktif berbasis **Streamlit** untuk inference/prediksi.

---

## 📊 Dataset dan Preprocessing

### 🔗 Sumber Dataset
Dataset yang digunakan berasal dari Kaggle:

- **Hotel Booking Demand Dataset**  
  https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

---

### 📈 Jumlah Data
- Total data: **±119.390 baris** (booking record)
- Target/label: **`is_canceled`**  
  - `1` = booking dibatalkan  
  - `0` = booking tidak dibatalkan

---

### 🗂️ Jenis Data
- **Data tabular**

---

### ⚙️ Tahapan Preprocessing
Tahapan preprocessing yang dilakukan meliputi:

- **Memilih fitur yang digunakan** dan memastikan kolom target `is_canceled` sesuai
- **Menangani missing values**
  - numerik: imputasi 
  - kategorikal: imputasi
- **Encoding fitur kategorikal**
  - Untuk **MLP_OHE**: One-Hot Encoding (OHE)
  - Untuk **TabNet / FTTransformer**: encoding sesuai pipeline yang disimpan pada model
- **Scaling/normalisasi fitur numerik**
  - menggunakan StandardScaler/MinMaxScaler 

Semua preprocessor + metadata disimpan supaya inference konsisten dengan training.

---

## 🧠 Model yang Digunakan

### 1) MLP_OHE
Model Neural Network untuk data tabular dengan **One-Hot Encoding** pada fitur kategorikal.

**Detail:**
- Input: fitur tabular (numerik + kategorikal)
- Preprocessing: imputasi + OHE + scaling 

**Kelebihan:**
- Pipeline relatif sederhana dan stabil untuk inference
- Cocok sebagai baseline kuat untuk data tabular
- Mudah dijalankan cepat di CPU

**Kekurangan:**
- One-Hot Encoding bisa membuat dimensi fitur membesar
- Kadang kalah dari arsitektur tabular modern pada dataset tertentu

---

### 2) TabNet
Model tabular berbasis deep learning dengan mekanisme **attentive feature selection**.

**Detail:**
- Input: fitur tabular setelah preprocessing TabNet
- Preprocessing: menggunakan `preprocessors.pkl` 

**Kelebihan:**
- Bisa belajar seleksi fitur secara adaptif
- Performa sering bagus di dataset tabular tanpa terlalu banyak feature engineering

**Kekurangan:**
- Inference/training bisa lebih berat dibanding MLP
- Sensitif terhadap konfigurasi hyperparameter

---

### 3) FTTransformer
Transformer untuk data tabular (numerik + kategorikal) yang memodelkan interaksi fitur secara kuat.

**Detail:**
- Input: fitur tabular dengan encoding sesuai preprocessor FTTransformer
- Preprocessing: menggunakan `preprocessor.pkl` 

**Kelebihan:**
- Mampu menangkap interaksi kompleks antar fitur
- Sering kompetitif/unggul untuk data tabular modern

**Kekurangan:**
- Lebih berat dari MLP (butuh resource lebih untuk inference)
- Sensitif jika preprocessing/metadata tidak benar-benar sama dengan training

## 📊 Hasil Evaluasi Model (ringkas)

Hasil ringkasan metrik dapat dilihat di:
- `reports/figures/metrics_summary.csv`
- `reports/figures/metrics_summary.md`

Tabel ringkas :

| Model | Best Threshold | Test Accuracy |
|---|---:|---:|
| MLP_OHE | 0.6322 | 0.8359 |
| TabNet | 0.3500 | 0.8372 |
| FTTransformer | 0.4400 | 0.8362 |

---

##  Panduan Menjalankan Aplikasi Streamlit (Lokal)

## 🌐 Panduan Menjalankan Aplikasi Streamlit (Lokal)

### 1) Clone repository
git clone https://github.com/BimmBB/Project-UAP.git
cd Project-UAP


### 2) Buat virtual environment dan install dependencies
python -m venv .venv
.venv\Scripts\activate

### 3) Install dependencies
pip install -r requirements.txt

### 4) Pastikan folder model sudah ada
models/
  mlp_ohe/
  tabnet/
  fttransformer/
reports/figures/

### 5) Jalankan aplikasi streamlit
streamlit run streamlit_app.py

---

Author

Nama: Bima Bhakti Brawijaya

NIM : 202210370311168

Prodi: Informatika 

