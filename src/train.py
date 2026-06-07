import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

def train_and_evaluate(df):
    """
    Melatih model RandomForest untuk memprediksi days_until_empty
    """
    features = ['stock_current', 'minimum_stock', 'average_daily_usage', 'stock_turnover_rate']
    target = 'days_until_empty'
    
    # Filter out rows where target is 999 (meaning no usage) for better training if desired
    # df = df[df['days_until_empty'] < 999]
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Training
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluasi
    import math
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = math.sqrt(mean_squared_error(y_test, predictions))
    
    print(f"Model Evaluasi -> MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    
    # Simpan Model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/best_model.pkl')
    
    return model, mae, rmse
