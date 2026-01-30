# src/evaluate.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error
import numpy as np
import json
from model import DemandLSTM

# Paths
BASE_DIR = '/Users/kartikaysharma/Desktop/demand_forecasting'
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# Device
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# Load processed data
df = pd.read_csv(os.path.join(DATA_DIR, 'processed_sales.csv'))

# Load product mapping
with open(os.path.join(DATA_DIR, 'product_map.json')) as f:
    product2idx = json.load(f)

# Map product_id to index, handle unseen products
df['product_idx'] = df['product_id'].map(product2idx)
max_idx = max(product2idx.values()) + 1
df['product_idx'] = df['product_idx'].fillna(max_idx).astype('int64')

FEATURE_COLS = [c for c in df.columns if c not in ['date','product_id','target_demand','product_idx']]

# Dataset class
class EvalDataset(Dataset):
    def __init__(self, df):
        self.X = df[FEATURE_COLS].values.astype('float32')
        self.y = df['target_demand'].values.astype('float32')
        self.product_idx = df['product_idx'].values.astype('int64')
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx]).unsqueeze(0),
                torch.tensor(self.product_idx[idx]),
                torch.tensor(self.y[idx]))

dataset = EvalDataset(df)
loader = DataLoader(dataset, batch_size=64, shuffle=False)

# Load model
model = DemandLSTM(n_products=len(product2idx)+1, emb_dim=8, input_size=len(FEATURE_COLS)).to(device)
model.load_state_dict(torch.load(os.path.join(MODEL_DIR,'demand_model.pth'), map_location=device))
model.eval()

# Evaluation loop
all_preds, all_y = [], []
with torch.no_grad():
    for X, idxs, y in loader:
        X, idxs = X.to(device), idxs.to(device)
        pred = model(X, idxs)
        all_preds.extend(pred.cpu().numpy())
        all_y.extend(y.numpy())

rmse = np.sqrt(mean_squared_error(all_y, all_preds))
print(f"RMSE: {rmse:.4f}")
