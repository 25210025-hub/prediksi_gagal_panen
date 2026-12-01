import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 500

# Parameter cuaca dan lahan
jenis_tanaman = np.random.choice(
    ['Padi', 'Jagung', 'Kedelai', 'Kentang'], n_samples
)
curah_hujan = np.random.uniform(300, 2800, n_samples)  # mm/tahun
suhu_rata = np.random.uniform(18, 36, n_samples)  # Celcius
pestisida = np.random.uniform(5, 150, n_samples)  # ton/area

# Simulasi perhitungan hasil panen (ton/hektar) berdasarkan kondisi cuaca ideal
hasil_panen = []
for i in range(n_samples):
  base = {'Padi': 6.0, 'Jagung': 5.5, 'Kedelai': 2.8, 'Kentang': 15.0}[
      jenis_tanaman[i]
  ]

  # Penalti jika kekeringan (< 800 mm) atau banjir (> 2200 mm)
  faktor_hujan = 1.0
  if curah_hujan[i] < 800:
    faktor_hujan = 0.45
  elif curah_hujan[i] > 2200:
    faktor_hujan = 0.50

  # Penalti jika suhu terlalu panas (> 32 C)
  faktor_suhu = 0.65 if suhu_rata[i] > 32 else 1.0

  # Efek pestisida optimal
  faktor_pestisida = 1.1 if 30 <= pestisida[i] <= 110 else 0.85

  panen = (
      base * faktor_hujan * faktor_suhu * faktor_pestisida
      + np.random.normal(0, 0.3)
  )
  hasil_panen.append(round(max(0.5, panen), 2))

df = pd.DataFrame({
    'Jenis_Tanaman': jenis_tanaman,
    'Curah_Hujan_mm': np.round(curah_hujan, 1),
    'Suhu_Celcius': np.round(suhu_rata, 1),
    'Pestisida_Ton': np.round(pestisida, 1),
    'Hasil_Panen_Ton_Ha': hasil_panen,
})

df.to_csv('dataset_panen.csv', index=False)
print('Dataset berhasil dibuat: dataset_panen.csv (500 baris)')