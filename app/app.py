# app.py
import streamlit as st
import pandas as pd
import torch
import joblib
import json
import sys
from pathlib import Path
import numpy as np

# Add parent directory to sys.path so 'src' can be imported
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.model import DemandLSTM  # make sure app.py is in the project root

# Paths
MODEL_PATH = Path("models/demand_model.pth")
PRODUCT_MAP_PATH = Path("models/product_map.json")
SCALER_PATH = Path("data/scaler.pkl")

# Check if model exists
if not MODEL_PATH.exists():
    st.error(f"Model file not found at {MODEL_PATH}. Train using train.py first!")
    st.stop()

# Load artifacts
with open(PRODUCT_MAP_PATH) as f:
    product2idx = json.load(f)

scaler = joblib.load(SCALER_PATH)

# Initialize model
n_products = len(product2idx)
emb_dim = 8
input_size = 6  # historical_sales, price, promotion_flag, dayofweek, is_weekend, month
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = DemandLSTM(n_products, emb_dim, input_size).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

# Streamlit UI
st.title("📈 Product Demand Forecasting")

# User inputs
product_id = st.number_input("Product ID", min_value=0, value=1000)
historical_sales = st.number_input("Historical Sales", min_value=0, value=10)
price = st.number_input("Price", min_value=0.0, value=10.0)
promotion_flag = st.selectbox("Promotion?", [0, 1])
dayofweek = st.number_input("Day of Week", min_value=0, max_value=6, value=0)
is_weekend = 1 if dayofweek >= 5 else 0
month = st.number_input("Month", min_value=1, max_value=12, value=1)

if st.button("Predict Demand"):
    try:
        # Map product_id
        product_idx = product2idx.get(str(product_id), 0)

        # Prepare input features
        X = np.array([[historical_sales, price, promotion_flag, dayofweek, is_weekend, month]], dtype=np.float32)
        X_scaled = scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(1).to(device)
        product_idx_tensor = torch.tensor([product_idx], dtype=torch.long).to(device)

        # Predict
        with torch.no_grad():
            pred = model(X_tensor, product_idx_tensor).item()

        st.success(f"Predicted Demand for today: {pred:.2f}")

        # --- 7-day forecast ---
        forecast = []
        current_day = dayofweek
        current_month = month

        for i in range(7):
            is_weekend = 1 if current_day >= 5 else 0
            X_next = np.array([[historical_sales, price, promotion_flag, current_day, is_weekend, current_month]], dtype=np.float32)
            X_next_scaled = scaler.transform(X_next)
            X_next_tensor = torch.tensor(X_next_scaled, dtype=torch.float32).unsqueeze(1).to(device)
            product_idx_tensor = torch.tensor([product_idx], dtype=torch.long).to(device)

            with torch.no_grad():
                pred_next = model(X_next_tensor, product_idx_tensor).item()
            forecast.append(pred_next)

            # Update day and month
            current_day = (current_day + 1) % 7
            if current_day == 0:
                current_month = current_month if current_month < 12 else 1

        st.line_chart(forecast, use_container_width=True)
        st.caption("7-day predicted demand trend")

    except Exception as e:
        st.error(f"Error during prediction: {e}")
