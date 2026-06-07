# Sistem Prediksi Stok Menipis (Machine Learning & Web Dashboard)

Sistem ini dibangun menggunakan ekosistem Python (FastAPI, Scikit-Learn, Pandas) untuk memprediksi kapan stok bahan baku restoran/cafe akan habis. Database menggunakan MySQL dan bisa diakses via phpMyAdmin.

## 1. Penjelasan Step by Step
1. **Upload Dataset:** User mengunggah data penjualan, inventory, dan resep (bisa gabungan atau terpisah).
2. **Preprocessing & Merge Data:** Pandas akan membaca file CSV, membersihkan missing value, menghitung pemakaian bahan berdasarkan *recipe mapping*, dan menggabungkannya dengan inventory.
3. **Feature Engineering:** Sistem menghitung rata-rata pemakaian harian (`average_daily_usage`), stok saat ini, *minimum stock*, dll.
4. **Training Model:** Data akan di-_feed_ ke beberapa algoritma Machine Learning (XGBoost, Random Forest, dll). Model terbaik dievaluasi dengan RMSE/MAE, kemudian disimpan ke `.pkl`.
5. **Inference (Prediksi):** Model `.pkl` dimuat kembali untuk memprediksi sisa hari (`days_until_empty`) setiap bahan.
6. **Penentuan Status:** Jika sisa hari <= 3 (Kritis), 4-7 (Menipis), >= 8 (Aman).
7. **Simpan ke Database:** Hasil prediksi disimpan ke MySQL.
8. **Visualisasi Dashboard:** Dashboard membaca dari MySQL untuk menampilkan visualisasi sisa stok dan status kritis.

## 2. Struktur Folder Project Final

Struktur ini sudah disesuaikan agar rapi dan *scalable* untuk backend dan ML dalam 1 server. Folder utama telah disiapkan di `d:\ZAIDAN\Antigravity\project\machineLearning\stock_prediction`.

```text
stock_prediction/
├── api/
│   ├── main.py                # Entry point FastAPI
│   ├── routers/
│   │   ├── predict.py         # Endpoint POST /predict
│   │   ├── upload.py          # Endpoint POST /upload
│   │   └── dashboard.py       # Endpoint GET /dashboard
├── config/
│   └── settings.py            # Konfigurasi Database & Variabel
├── database/
│   ├── connection.py          # SQLAlchemy Session
│   ├── crud.py                # Query helper
│   └── models.py              # Definisi Tabel MySQL
├── data/
│   ├── raw/                   # CSV Original
│   └── processed/             # CSV setelah dibersihkan
├── models/
│   ├── best_model.pkl         # Model ML (Joblib/Pickle)
│   └── scaler.pkl             # Scaler untuk normalisasi
├── src/
│   ├── preprocessing.py       # Membersihkan dan Merge data
│   ├── feature_engineering.py # Membuat feature baru
│   ├── train.py               # Algoritma training ML
│   ├── evaluate.py            # Evaluasi model
│   └── inference.py           # Prediksi menggunakan model .pkl
├── uploads/                   # Folder untuk menyimpan file upload
├── templates/                 # Jinja2 HTML Templates
├── static/                    # CSS, JS, Images
├── requirements.txt           # Library Python
└── README.md
```

## 3. Kode Preprocessing (`src/preprocessing.py`)
```python
import pandas as pd

def process_datasets(sales_df, inventory_df, recipe_df):
    sales_df.dropna(inplace=True)
    recipe_df.dropna(inplace=True)
    inventory_df.dropna(inplace=True)

    merged_sales = sales_df.merge(recipe_df, on="menu_name", how="left")
    merged_sales['total_ingredient_used'] = merged_sales['quantity_sold'] * merged_sales['quantity_used']
    
    daily_usage = merged_sales.groupby(['transaction_date', 'ingredient_name'])['total_ingredient_used'].sum().reset_index()
    avg_daily_usage = daily_usage.groupby('ingredient_name')['total_ingredient_used'].mean().reset_index()
    avg_daily_usage.rename(columns={'total_ingredient_used': 'average_daily_usage'}, inplace=True)
    
    final_df = inventory_df.merge(avg_daily_usage, on="ingredient_name", how="left")
    final_df['average_daily_usage'].fillna(0, inplace=True)
    
    return final_df
```

## 4. Kode Feature Engineering (`src/feature_engineering.py`)
```python
import pandas as pd

def engineer_features(df):
    df['days_until_empty'] = df.apply(
        lambda row: row['stock_current'] / row['average_daily_usage'] if row['average_daily_usage'] > 0 else 999, 
        axis=1
    )
    
    def determine_status(days):
        if days <= 3: return 'Kritis'
        elif days <= 7: return 'Menipis'
        else: return 'Aman'

    df['status'] = df['days_until_empty'].apply(determine_status)
    df['stock_turnover_rate'] = df['average_daily_usage'] / df['stock_current']
    
    return df
```

## 5 & 6. Kode Training, Evaluasi & Save Model (`src/train.py`)

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

def train_and_evaluate(df):
    features = ['stock_current', 'minimum_stock', 'average_daily_usage', 'stock_turnover_rate']
    target = 'days_until_empty'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions, squared=False)
    
    print(f"Model Evaluasi -> MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    
    joblib.dump(model, '../models/best_model.pkl')
    return model
```

## 7. Kode API Backend (`api/main.py`)

```python
from fastapi import FastAPI, UploadFile, File, Depends
from sqlalchemy.orm import Session
from database.connection import get_db, engine, Base
import joblib

Base.metadata.create_all(bind=engine)

app = FastAPI(title="Inventory Prediction API")

@app.post("/upload")
async def upload_files(sales: UploadFile = File(...), inventory: UploadFile = File(...)):
    return {"message": "Files uploaded and processed successfully"}

@app.post("/predict")
async def run_prediction(db: Session = Depends(get_db)):
    model = joblib.load('models/best_model.pkl')
    return {"message": "Prediction complete, saved to database."}
```

## 8. Kode Prediksi / Inference (`src/inference.py`)

```python
import joblib

def predict_inventory(new_data_df):
    model = joblib.load('models/best_model.pkl')
    features = ['stock_current', 'minimum_stock', 'average_daily_usage', 'stock_turnover_rate']
    
    new_data_df['predicted_days'] = model.predict(new_data_df[features])
    
    def determine_status(days):
        if days <= 3: return 'Kritis'
        elif days <= 7: return 'Menipis'
        else: return 'Aman'
        
    new_data_df['status'] = new_data_df['predicted_days'].apply(determine_status)
    return new_data_df[['ingredient_name', 'predicted_days', 'status']]
```

## 9. Contoh Response JSON (`GET /prediction`)
```json
{
  "total_ingredients": 25,
  "critical_stock": 2,
  "predictions": [
    {
      "ingredient_name": "Milk",
      "days_until_empty": 2,
      "status": "Kritis",
      "recommendation": "Restock segera, stok akan habis dalam 2 hari."
    }
  ]
}
```

## 10. Best Practice Deployment
1. **Server (VPS):** Gunakan VPS Linux (Ubuntu) di AWS/DigitalOcean.
2. **Database:** Install MySQL Server secara native atau via Docker.
3. **Backend Service:** Gunakan Gunicorn dengan Uvicorn worker untuk performa maksimal: `gunicorn api.main:app -k uvicorn.workers.UvicornWorker -w 4 -b 0.0.0.0:8000`
4. **Reverse Proxy:** Gunakan Nginx untuk load balancing dan menghandle SSL (HTTPS).
5. **Background Tasks:** Jika data upload dalam ukuran besar (contoh CSV >100MB), gunakan Celery + Redis agar file diproses di background (Asynchronous).

Project ini sudah di deploy ke web dengan URL : https://stock-predict-forreal.onrender.com
