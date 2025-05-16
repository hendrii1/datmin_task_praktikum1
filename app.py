import pandas as pd
import pickle
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

# Load data bersih
df = pd.read_csv('model/peforma_cleaned.csv')

# Load model clustering
kmeans_model = pickle.load(open('./model/save-model/cluster.pkl', 'rb'))

# Tampilkan judul aplikasi
st.title('Aplikasi Clustering Nilai Siswa')

# Tampilkan tabel data awal
st.subheader('Data Nilai Siswa (Sudah Dibersihkan)')
st.dataframe(df)

# Pastikan kolom kategori diencoding sebelum prediksi
gender_map = {'female': 0, 'male': 1}
race_map = {'group A': 0, 'group B': 1, 'group C': 2, 'group D': 3, 'group E': 4}
parent_education_map = {"associate's degree": 0, "bachelor's degree": 1, 
                        'high school': 2, "master's degree": 3, 'some college': 4, 'some high school': 5}
lunch_map = {'free/reduced': 0, 'standard': 1}
course_map = {'completed': 0, 'none': 1}

# Apply mapping
df['gender'] = df['gender'].map(gender_map)
df['race/ethnicity'] = df['race/ethnicity'].map(race_map)
df['parental level of education'] = df['parental level of education'].map(parent_education_map)
df['lunch'] = df['lunch'].map(lunch_map)
df['test preparation course'] = df['test preparation course'].map(course_map)

# Prediksi cluster dari model yang sudah ada
features = ['gender','race/ethnicity','parental level of education','lunch',
            'test preparation course','math score','reading score','writing score','final score']
df['cluster'] = kmeans_model.predict(df[features])

# Map cluster ke deskripsi
cluster_description = {0: 'Baik', 1: 'Kurang', 2: 'Cukup'}
df['cluster description'] = df['cluster'].map(cluster_description)

# Tampilkan hasil clustering
st.subheader('Hasil Clustering')
st.dataframe(df[['gender','race/ethnicity','parental level of education','lunch',
                 'test preparation course','math score','reading score','writing score','final score',
                 'cluster','cluster description']])

# Visualisasi Bar Plot - Parental Level of Education vs Final Score
st.subheader('Perbandingan Tingkat Pendidikan Orang Tua terhadap Nilai Akhir Siswa')
plt.figure(1)
sns.barplot(data=df, x='parental level of education', hue='gender', y='final score')
plt.xticks(rotation=15, fontsize=8)
st.pyplot(plt)

# Visualisasi Bar Plot - Test Preparation Course vs Lunch
st.subheader('Perbandingan Test Preparation Course dan Lunch')
plt.figure(2)
sns.barplot(data=df, x='test preparation course', hue='lunch', y='final score')
st.pyplot(plt)

# Visualisasi Pie Chart
st.subheader('Distribusi Data Kategorikal')
fig, axs = plt.subplots(2, 2, figsize=(12, 10))

# Gender Pie chart
axs[0, 0].pie(df.groupby('gender').size(), labels=df['gender'].unique(), autopct='%.0f%%', colors=sns.color_palette('pastel'))
axs[0, 0].set_title('Gender')

# Parental level of education Pie chart
axs[0, 1].pie(df.groupby('parental level of education').size(), labels=df['parental level of education'].unique(), autopct='%.0f%%', colors=sns.color_palette('pastel'))
axs[0, 1].set_title('Parental Level of Education')

# Test Preparation Course Pie chart
axs[1, 0].pie(df.groupby('test preparation course').size(), labels=df['test preparation course'].unique(), autopct='%.0f%%', colors=sns.color_palette('pastel'))
axs[1, 0].set_title('Test Preparation Course')

# Lunch Pie chart
axs[1, 1].pie(df.groupby('lunch').size(), labels=df['lunch'].unique(), autopct='%.0f%%', colors=sns.color_palette('pastel'))
axs[1, 1].set_title('Lunch')

st.pyplot(fig)

# Kesimpulan
st.write("""
    **Kesimpulan:**
    - Tingkat pendidikan orang tua berpengaruh pada nilai siswa, dengan siswa dari orang tua berpendidikan lebih tinggi cenderung memiliki nilai lebih baik.
    - Test preparation course meningkatkan nilai siswa, dengan peserta course memiliki nilai lebih tinggi.
    -Jenis makan siang tidak menunjukkan pengaruh signifikan terhadap nilai akhir siswa.
""")

# Visualisasi histogram distribusi nilai
st.subheader('Distribusi Nilai Siswa per Mata Pelajaran')
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
sns.histplot(df['math score'], bins=25, color='blue', kde=True, ax=axs[0])
axs[0].set_title('Math Score')
sns.histplot(df['reading score'], bins=25, color='orange', kde=True, ax=axs[1])
axs[1].set_title('Reading Score')
sns.histplot(df['writing score'], bins=25, color='green', kde=True, ax=axs[2])
axs[2].set_title('Writing Score')
st.pyplot(fig)

# Visualisasi scatter plot 3D interaktif berdasarkan cluster
st.subheader('Visualisasi Scatter Plot 3D Nilai Siswa dengan Cluster')
fig_3d = px.scatter_3d(df, x='math score', y='reading score', z='writing score',
                       color='cluster description',
                       labels={'math score':'Math Score', 'reading score':'Reading Score', 'writing score':'Writing Score'},
                       title='Nilai Siswa Berdasarkan Cluster')
st.plotly_chart(fig_3d, use_container_width=True)

# Kesimpulan
st.write("""
    **Kesimpulan dari 3D Grafik:**
    - Korelasi Negatif: Terdapat korelasi negatif antara nilai Menulis dan Matematika, dimana semakin tinggi nilai Menulis, semakin rendah nilai Matematika.
    - Pemutusan yang Jelas: Ada pemisahan jelas antara siswa dengan nilai Membaca tinggi (warna pink) yang cenderung memiliki nilai Matematika lebih rendah, dan siswa dengan nilai Membaca rendah (warna biru) yang cenderung memiliki nilai Matematika lebih tinggi.
    Ini menunjukkan bahwa siswa dengan kemampuan Membaca lebih tinggi mungkin mengalami kesulitan di Matematika.
""")

# Saran
st.subheader('Saran')
st.write("""
    **Dengan membagi cluster menjadi 3 bagian (baik, cukup, dan kurang), kita dapat melakukan treatment yang berbeda-beda tergantung cluster, sebagai contoh:**
    - Cluster 0 (baik), pengajar dapat meningkatkan tingkat kesulitan belajar siswa
    - Cluster 1 (kurang), pengajar dapat menambah jam belajar dan memperbanyak tes persiapan
    - Cluster 2 (cukup), pengajar dapat memberikan tes latihan soal lebih banya
""")