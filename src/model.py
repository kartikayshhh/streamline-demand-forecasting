import torch
import torch.nn as nn

class DemandLSTM(nn.Module):
    def __init__(self, n_products, emb_dim, input_size, hidden_size=128, num_layers=1, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_products, emb_dim)
        self.lstm = nn.LSTM(input_size + emb_dim, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x_seq, product_idx):
        emb = self.emb(product_idx)  # (batch, emb_dim)
        emb_seq = emb.unsqueeze(1).repeat(1, x_seq.size(1), 1)
        x = torch.cat([x_seq, emb_seq], dim=2)
        out, (h, c) = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(1)
    
