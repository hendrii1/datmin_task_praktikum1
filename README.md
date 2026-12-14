# Aplikasi Clustering Nilai Siswa (K-Means & Streamlit)

**Pengembang:**
- **Nama:** Muhammad Hendri Adi Fardana
- **NIM:** `1204220127`
- **Mata Kuliah:** Data Mining — S1 Sistem Informasi, Telkom University Surabaya

---

## Ringkasan & Highlight Proyek

Aplikasi analitik dan *dashboard* interaktif berbasis **Streamlit** untuk mengelompokkan performa akademik siswa menggunakan **K-Means Clustering** (`k = 3`: *Baik*, *Cukup*, dan *Kurang*) serta menyajikan eksplorasi data dan visualisasi 3D nilai siswa.

- **Preprocessing & Pembersihan Data:** Membersihkan data nilai (`150` baris awal menjadi `148` baris setelah penghapusan *outlier* via IQR), menambahkan fitur rata-rata `final score`, melakukan *standardization* (`StandardScaler`) pada skor numerik, serta *label encoding* pada fitur kategorikal.
- **Segmentasi & Dashboard Interaktif:** Melatih model `KMeans` (`random_state=24`), menyimpannya ke `cluster.pkl`, dan menampilkannya melalui *bar plot*, *pie chart*, histogram, serta *scatter plot* 3D interaktif (Plotly).
- **Insight Pendukung Keputusan:** Membantu pemetaan pola performa siswa agar pendekatan pengajaran dapat disesuaikan per klaster.

## Struktur Proyek

```text
├── model/
│   ├── save-model/
│   │   └── cluster.pkl
│   ├── StudentsPerformance.csv
│   ├── model.ipynb
│   └── peforma_cleaned.csv
└── app.py
```

- `model/StudentsPerformance.csv` — Dataset awal nilai siswa.
- `model/model.ipynb` — *Notebook* tahapan *data cleaning*, *preprocessing*, penentuan jumlah klaster, pelatihan model K-Means, penyimpanan `cluster.pkl`, dan uji prediksi data baru.
- `model/peforma_cleaned.csv` — Dataset hasil pembersihan *outlier* dan penambahan kolom `final score`.
- `model/save-model/cluster.pkl` — Model K-Means tersimpan yang dimuat oleh aplikasi Streamlit.
- `app.py` — Aplikasi web Streamlit untuk menampilkan data, hasil prediksi klaster, grafik eksplorasi, dan *scatter plot* 3D interaktif.

## Instalasi & Menjalankan Aplikasi

1. Pasang dependensi yang digunakan pada *notebook* dan aplikasi Streamlit:
   ```bash
   pip install pandas numpy matplotlib seaborn plotly scikit-learn streamlit
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```