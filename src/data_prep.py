# src/data_prep.py
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
import json

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_DIR = DATA_DIR

RAW_FN = DATA_DIR / "raw_sales.csv"

def prepare(seq_lags=[1,7,14], roll_windows=[7], emb_cols=['product_id']):
    df = pd.read_csv(RAW_FN, parse_dates=["date"])
    df = df.sort_values(["product_id","date"]).reset_index(drop=True)

    # Time features
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)

    # Lags and rolling
    for lag in seq_lags:
        df[f"lag_{lag}"] = df.groupby('product_id')['target_demand'].shift(lag)
    for w in roll_windows:
        df[f"roll_{w}"] = df.groupby('product_id')['target_demand'].transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())

    # Drop NaNs after lags
    df = df.dropna().reset_index(drop=True)

    # Encode product_id
    products = sorted(df['product_id'].unique().tolist())
    product2idx = {p:i for i,p in enumerate(products)}
    df['product_idx'] = df['product_id'].map(product2idx)

    # Feature columns
    feat_cols = [f"lag_{l}" for l in seq_lags] + [f"roll_{w}" for w in roll_windows] + ['price','promotion_flag','holiday_flag','economic_index','dayofweek','is_weekend','month']
    
    # Scale numeric columns
    scaler = StandardScaler()
    df[feat_cols] = scaler.fit_transform(df[feat_cols])

    # Save processed data and artifacts
    OUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(df).to_csv(OUT_DIR / "processed_sales.csv", index=False)
    joblib.dump(scaler, OUT_DIR / "scaler.pkl")
    with open(OUT_DIR / "product_map.json","w") as f:
        json.dump(product2idx, f)

    print("Processed CSV saved at:", OUT_DIR / "processed_sales.csv")
    print("Scaler saved at:", OUT_DIR / "scaler.pkl")
    print("Product map saved at:", OUT_DIR / "product_map.json")

if __name__ == "__main__":
    prepare()
