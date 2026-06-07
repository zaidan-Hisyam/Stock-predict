from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from database.connection import get_db, engine, Base
from database import models
import pandas as pd
import joblib
import os
import json
from src.preprocessing import process_datasets
from src.feature_engineering import engineer_features
from src.train import train_and_evaluate

# Buat tabel jika belum ada (try-except agar tidak crash jika MySQL belum jalan saat start)
try:
    Base.metadata.create_all(bind=engine)
except Exception as e:
    print(f"Warning: Gagal membuat tabel di database. Pastikan MySQL aktif: {e}")

app = FastAPI(title="Inventory Prediction System")

# Pastikan static dan templates directory ada
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
os.makedirs("uploads/temp", exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload_files(
    industry_type: str = Form(...),
    sales: UploadFile = File(...), 
    inventory: UploadFile = File(...), 
    recipe: UploadFile = None
):
    try:
        sales_path = f"uploads/temp/{sales.filename}"
        inv_path = f"uploads/temp/{inventory.filename}"
        
        with open(sales_path, "wb") as f: 
            f.write(await sales.read())
            
        with open(inv_path, "wb") as f: 
            f.write(await inventory.read())
            
        recipe_filename = None
        if industry_type == "food" and recipe is not None and recipe.filename != "":
            recipe_path = f"uploads/temp/{recipe.filename}"
            with open(recipe_path, "wb") as f: 
                f.write(await recipe.read())
            recipe_filename = recipe.filename
            
        # Simpan metadata upload
        metadata = {
            "industry_type": industry_type,
            "sales_file": sales.filename,
            "inventory_file": inventory.filename,
            "recipe_file": recipe_filename
        }
        with open("uploads/temp/metadata.json", "w") as f:
            json.dump(metadata, f)
            
        return {"message": f"Dataset {industry_type.upper()} berhasil diunggah dan disimpan."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_model():
    metadata_path = "uploads/temp/metadata.json"
    
    # Jika tidak ada file upload, train menggunakan dummy data
    if not os.path.exists(metadata_path):
        from sklearn.ensemble import RandomForestRegressor
        df = pd.DataFrame({
            'stock_current': [100, 50, 10, 0, 80, 5, 40],
            'minimum_stock': [20, 20, 10, 5, 15, 2, 10],
            'average_daily_usage': [10, 5, 2, 0, 8, 1, 4],
            'stock_turnover_rate': [0.1, 0.1, 0.2, 0, 0.1, 0.2, 0.1]
        })
        y = [10.0, 10.0, 5.0, 0.0, 10.0, 5.0, 10.0]
        
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(df, y)
        
        os.makedirs('models', exist_ok=True)
        joblib.dump(model, 'models/best_model.pkl')
        
        return {"message": "Model dilatih sukses dengan DUMMY data (karena tidak ada file upload)."}
        
    # Jika ada file upload, train dengan data asli
    try:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
            
        industry_type = metadata.get("industry_type", "food")
        sales_path = f"uploads/temp/{metadata['sales_file']}"
        inv_path = f"uploads/temp/{metadata['inventory_file']}"
        
        sales_df = pd.read_csv(sales_path)
        inventory_df = pd.read_csv(inv_path)
        
        recipe_df = None
        if industry_type == "food" and metadata.get("recipe_file"):
            recipe_path = f"uploads/temp/{metadata['recipe_file']}"
            recipe_df = pd.read_csv(recipe_path)
            
        # Preprocessing
        final_df = process_datasets(sales_df, inventory_df, recipe_df)
        
        # Feature Engineering
        final_df = engineer_features(final_df)
        
        # Train
        model, mae, rmse = train_and_evaluate(final_df)
        
        return {
            "message": "Model berhasil dilatih dengan data unggahan Anda!",
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "data_rows": len(final_df)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal melatih model: {str(e)}")

@app.post("/predict")
async def run_prediction(db: Session = Depends(get_db)):
    if not os.path.exists('models/best_model.pkl'):
        raise HTTPException(status_code=400, detail="Model belum dilatih. Harap jalankan training terlebih dahulu.")
        
    model = joblib.load('models/best_model.pkl')
    metadata_path = "uploads/temp/metadata.json"
    
    # Jika tidak ada upload, pakai dummy predictions
    if not os.path.exists(metadata_path):
        predictions = [
            {"ingredient_name": "Milk", "days_until_empty": 2.0, "status": "Kritis"},
            {"ingredient_name": "Flour", "days_until_empty": 1.0, "status": "Kritis"},
            {"ingredient_name": "Coffee Beans", "days_until_empty": 6.0, "status": "Menipis"},
            {"ingredient_name": "Eggs", "days_until_empty": 4.0, "status": "Menipis"},
            {"ingredient_name": "Sugar", "days_until_empty": 15.0, "status": "Aman"},
            {"ingredient_name": "Salt", "days_until_empty": 30.0, "status": "Aman"}
        ]
    else:
        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
                
            industry_type = metadata.get("industry_type", "food")
            sales_path = f"uploads/temp/{metadata['sales_file']}"
            inv_path = f"uploads/temp/{metadata['inventory_file']}"
            
            sales_df = pd.read_csv(sales_path)
            inventory_df = pd.read_csv(inv_path)
            
            recipe_df = None
            if industry_type == "food" and metadata.get("recipe_file"):
                recipe_path = f"uploads/temp/{metadata['recipe_file']}"
                recipe_df = pd.read_csv(recipe_path)
                
            # Preprocessing
            final_df = process_datasets(sales_df, inventory_df, recipe_df)
            final_df = engineer_features(final_df)
            
            # Predict
            features = ['stock_current', 'minimum_stock', 'average_daily_usage', 'stock_turnover_rate']
            final_df['predicted_days'] = model.predict(final_df[features])
            
            # Pastikan tidak bernilai negatif dan bulatkan
            final_df['predicted_days'] = final_df['predicted_days'].apply(lambda x: round(max(0.0, float(x)), 1))
            
            def determine_status(days):
                if days <= 3: return 'Kritis'
                elif days <= 7: return 'Menipis'
                else: return 'Aman'
                
            final_df['status'] = final_df['predicted_days'].apply(determine_status)
            
            # Filter hanya record terbaru untuk setiap bahan/barang berdasarkan tanggal
            if 'transaction_date' in final_df.columns:
                final_df = final_df.sort_values('transaction_date').groupby('ingredient_name').last().reset_index()
            
            predictions = []
            for _, row in final_df.iterrows():
                predictions.append({
                    "ingredient_name": str(row['ingredient_name']),
                    "days_until_empty": float(row['predicted_days']),
                    "status": str(row['status'])
                })
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Gagal melakukan prediksi: {str(e)}")

    # Simpan hasil prediksi ke database MySQL secara aman
    try:
        # Hapus data sebelumnya agar sinkron
        db.query(models.PredictionHistory).delete()
        for p in predictions:
            pred_record = models.PredictionHistory(
                ingredient_name=p["ingredient_name"],
                days_until_empty=p["days_until_empty"],
                status=p["status"]
            )
            db.add(pred_record)
        db.commit()
    except Exception as e:
        print(f"Warning: Gagal menyimpan prediksi ke database MySQL (Aplikasi tetap berjalan): {e}")

    return {
        "message": "Prediction complete.",
        "predictions": predictions
    }

@app.get("/dashboard")
async def get_dashboard_summary(db: Session = Depends(get_db)):
    try:
        # Coba ambil dari DB jika ada data
        records = db.query(models.PredictionHistory).all()
        if records:
            total = len(records)
            critical = sum(1 for r in records if r.status == 'Kritis')
            safe = sum(1 for r in records if r.status == 'Aman')
            return {
                "total_ingredients": total,
                "critical_stock": critical,
                "safe_stock": safe
            }
    except Exception as e:
        print(f"Warning: Database query failed in dashboard summary: {e}")
        
    # Fallback
    return {
        "total_ingredients": 25,
        "critical_stock": 2,
        "safe_stock": 15
    }

@app.get("/", response_class=HTMLResponse)
async def render_web_ui(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html")

