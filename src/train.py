# train.py
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
import json
from model import DemandLSTM
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler

# Paths
DATA_PATH = Path("data/processed_sales.csv")
MODEL_PATH = Path("models/demand_model.pth")
PRODUCT_MAP_PATH = Path("models/product_map.json")
SCALER_PATH = Path("data/scaler.pkl")

# Load data
df = pd.read_csv(DATA_PATH)
with open(PRODUCT_MAP_PATH) as f:
    product2idx = json.load(f)

df['product_idx'] = df['product_id'].map(product2idx)
df['product_idx'] = df['product_idx'].fillna(0).astype('int64')

# Use only 6 features
feature_cols = ['historical_sales','price','promotion_flag','dayofweek','is_weekend','month']
X = df[feature_cols].values.astype(np.float32)
y = df['target_demand'].values.astype(np.float32)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, SCALER_PATH)

# Convert to tensors
X_tensor = torch.tensor(X_scaled).unsqueeze(1)  # seq_len=1
y_tensor = torch.tensor(y)
product_idx_tensor = torch.tensor(df['product_idx'].values, dtype=torch.long)

dataset = TensorDataset(X_tensor, product_idx_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Model parameters
n_products = len(product2idx)
emb_dim = 8
input_size = X_scaled.shape[1]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = DemandLSTM(n_products, emb_dim, input_size).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training
for epoch in range(5):
    model.train()
    total_loss = 0
    for xb, idxb, yb in loader:
        xb, idxb, yb = xb.to(device), idxb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb, idxb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}/5 Loss: {total_loss/len(loader):.4f}")

# Save model
MODEL_PATH.parent.mkdir(exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)
print("Model saved at:", MODEL_PATH)
