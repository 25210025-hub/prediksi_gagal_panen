import joblib
import pandas as pd
import streamlit as st

# Konfigurasi Halaman
st.set_page_config(
    page_title='Prediksi Risiko Gagal Panen', page_icon='🌾', layout='wide'
)

# Load Model AI
model = joblib.load('model_panen.pkl')
df_historis = pd.read_csv('dataset_panen.csv')

# Header Aplikasi
st.title('🌾 Sistem Prediksi Risiko Gagal Panen Pertanian')
st.markdown(
    '**Prototipe Sistem Cerdas Berbasis Machine Learning Regresi & Visualisasi'
    ' Data Cuaca**'
)
st.divider()

# Sidebar untuk Input Parameter
st.sidebar.header('⚙️ Input Parameter Cuaca & Lahan')
tanaman = st.sidebar.selectbox(
    'Pilih Jenis Tanaman:', ['Padi', 'Jagung', 'Kedelai', 'Kentang']
)
hujan = st.sidebar.slider('Curah Hujan Tahunan (mm):', 300, 2800, 1400)
suhu = st.sidebar.slider('Suhu Udara Rata-rata (°C):', 18.0, 36.0, 26.5)
pestisida = st.sidebar.slider('Penggunaan Pestisida (Ton):', 5, 150, 65)

# Standar normal hasil panen per tanaman (ton/ha)
standar_normal = {'Padi': 6.0, 'Jagung': 5.5, 'Kedelai': 2.8, 'Kentang': 15.0}

# Prediksi Real-time
input_data = pd.DataFrame({
    'Jenis_Tanaman': [tanaman],
    'Curah_Hujan_mm': [hujan],
    'Suhu_Celcius': [suhu],
    'Pestisida_Ton': [pestisida],
})

prediksi_panen = model.predict(input_data)
target_normal = standar_normal[tanaman]
persentase_capaian = (prediksi_panen / target_normal) * 100

# Kolom Hasil Prediksi
col1, col2 = st.columns(2)

with col1:
  st.subheader('📊 Hasil Estimasi & Status Risiko')
  st.metric(
      label=f'Estimasi Hasil Panen ({tanaman})',
      value=f'{prediksi_panen[0]:.2f} Ton / Ha',
      delta=f'{prediksi_panen[0] - target_normal:.2f} Ton dari target normal',
  )

  # Klasifikasi Tingkat Risiko Gagal Panen
  if persentase_capaian >= 80:
    st.success(
        '✅ **STATUS: RISIKO RENDAH (AMAN)** — Kondisi cuaca dan lahan optimal'
        ' untuk panen.'
    )
  elif 55 <= persentase_capaian < 80:
    st.warning(
        '⚠️ **STATUS: RISIKO SEDANG (WASPADA)** — Potensi penurunan hasil'
        ' panen. Perlu penyesuaian irigasi/pemupukan.'
    )
  else:
    st.error(
        '🚨 **STATUS: RISIKO TINGGI GAGAL PANEN** — Anomali cuaca ekstrem'
        ' terdeteksi! Segera lakukan mitigasi.'
    )

with col2:
  st.subheader('🌦️ Visualisasi Tren Data Historis Cuaca')
  df_filter = df_historis[df_historis['Jenis_Tanaman'] == tanaman]
  st.scatter_chart(
      data=df_filter,
      x='Curah_Hujan_mm',
      y='Hasil_Panen_Ton_Ha',
      color='#2e7d32',
  )
  st.caption(
      f'Grafik hubungan Curah Hujan (mm) terhadap Hasil Panen {tanaman}'
      ' (Ton/Ha).'
  )

st.divider()
st.caption(
    'Dikembangkan oleh: Julieta Putri Liogu (NIM: 25210085) | Proyek Akhir'
    ' Mata Kuliah Artificial Intelligence'
)