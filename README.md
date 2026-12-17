# Mini Project Machine Learning — Prediksi Keselamatan Penumpang Titanic

## Deskripsi
Proyek ini merupakan mini project Praktikum 12 Pembelajaran Mesin. Aplikasi menggunakan
algoritma Random Forest dari Scikit-Learn untuk memperkirakan peluang keselamatan penumpang
Titanic berdasarkan kelas tiket, jenis kelamin, usia, jumlah saudara/pasangan, jumlah orang
tua/anak, harga tiket, dan pelabuhan keberangkatan.

## Struktur Folder
```text
mini-project-ml/
├── README.md
├── requirements.txt
├── train_model.py
├── notebook/
│   └── P12_2401100039_septia_andhini.ipynb
├── app_streamlit.py
└── model_titanic.joblib   # dibuat setelah train_model.py berhasil dijalankan
```

## Instalasi
Gunakan Python 3.10 atau lebih baru. Jalankan perintah berikut di terminal:

```bash
pip install -r requirements.txt
```

## Dataset
Unduh dataset Titanic `train.csv` (misalnya dari dataset Titanic Kaggle).
Simpan file tersebut pada lokasi `datasets/titanic/train.csv` di dalam folder proyek.

## Melatih dan Menyimpan Model
Pastikan dataset sudah berada di lokasi yang benar, kemudian jalankan:

```bash
python train_model.py
```

Perintah tersebut akan melatih pipeline praproses dan Random Forest, mengevaluasi
akurasi cross-validation, lalu menghasilkan file `model_titanic.joblib`.

## Menjalankan Aplikasi
Setelah file model berhasil dibuat, jalankan:

```bash
streamlit run app_streamlit.py
```

Aplikasi akan terbuka di browser. Masukkan data penumpang, lalu klik tombol **Prediksi**.

## Keterbatasan
Prediksi didasarkan pada pola data historis Titanic dan bukan kepastian mengenai keselamatan
seseorang. Hasil model juga dipengaruhi kualitas, kelengkapan, dan keterbatasan dataset.
Proyek ini dibuat untuk tujuan pembelajaran, bukan untuk keputusan nyata.
