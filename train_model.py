import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load Dataset
df = pd.read_csv('dataset_panen.csv')
X = df[['Jenis_Tanaman', 'Curah_Hujan_mm', 'Suhu_Celcius', 'Pestisida_Ton']]
y = df['Hasil_Panen_Ton_Ha']

# 2. Preprocessing (Pendekatan 1: Encoding & Scaling)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), ['Curah_Hujan_mm', 'Suhu_Celcius', 'Pestisida_Ton']),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Jenis_Tanaman']),
    ]
)

# 3. Pipeline Model Random Forest Regressor (Pendekatan 2: ML Regresi)
model_pipeline = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42)),
    ]
)

# 4. Split Data (80% Latih, 20% Uji)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model_pipeline.fit(X_train, y_train)

# 5. Evaluasi Model (Angka untuk Laporan Ilmiah)
y_pred = model_pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print('=== HASIL EVALUASI MODEL RANDOM FOREST ===')
print(f'MAE      : {mae:.4f}')
print(f'RMSE     : {rmse:.4f}')
print(f'R2 Score : {r2:.4f}')

# 6. Simpan Model
joblib.dump(model_pipeline, 'model_panen.pkl')
print('Model berhasil disimpan ke: model_panen.pkl')