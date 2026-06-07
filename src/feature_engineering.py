import pandas as pd

def engineer_features(df):
    """
    Menambahkan feature tambahan dan label target
    """
    # Menghitung perkiraan sisa hari secara matematis untuk data simulasi
    df['days_until_empty'] = df.apply(
        lambda row: row['stock_current'] / row['average_daily_usage'] if row['average_daily_usage'] > 0 else 999, 
        axis=1
    )
    
    # Label Status
    def determine_status(days):
        if days <= 3:
            return 'Kritis'
        elif days <= 7:
            return 'Menipis'
        else:
            return 'Aman'

    df['status'] = df['days_until_empty'].apply(determine_status)
    
    # Feature tambahan: Stock turnover rate
    df['stock_turnover_rate'] = df.apply(
        lambda row: row['average_daily_usage'] / row['stock_current'] if row['stock_current'] > 0 else 0,
        axis=1
    )
    
    return df
