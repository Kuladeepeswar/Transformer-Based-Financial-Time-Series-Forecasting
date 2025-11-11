# src/models/model.py
import torch
import torch.nn as nn
import math

# --- 1. Positional Encoding ---
class PositionalEncoding(nn.Module):
    """Standard transformer positional encoding (batch-first)."""
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# --- 2. Stockformer Model ---
class Stockformer(nn.Module):
    """CNN + Transformer Encoder model for stock return prediction."""
    def __init__(self, num_features, embedding_dim=128, num_heads=8, num_layers=3, dropout=0.1):
        super(Stockformer, self).__init__()
        self.model_type = 'Transformer'
        
        # CNN feature embedding (local pattern extraction)
        self.embedding = nn.Conv1d(in_channels=num_features, out_channels=embedding_dim,
                                   kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(embedding_dim, dropout)
        
        # Transformer encoder stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layer (predict next-step return)
        self.output_layer = nn.Linear(embedding_dim, 1)

    def forward(self, src):
        """
        Args:
            src: tensor (batch_size, seq_len, num_features)
        Returns:
            predictions: tensor (batch_size,)
        """
        # 1. Apply CNN embedding
        src = src.permute(0, 2, 1)           # (batch, features, seq)
        src = self.relu(self.embedding(src)) # (batch, embed_dim, seq)
        src = src.permute(0, 2, 1)           # (batch, seq, embed_dim)

        # 2. Add positional encoding
        src = self.pos_encoder(src)

        # 3. Transformer encoder
        transformer_output = self.transformer_encoder(src)

        # 4. Use last timestep output
        last_output = transformer_output[:, -1, :]

        # 5. Linear output
        output = self.output_layer(last_output)

        return output.squeeze(-1)


# --- 3. Custom Losses ---
class AsymmetricMSELoss(nn.Module):
    """Penalizes predictions with wrong sign more heavily."""
    def __init__(self, alpha=2.5):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, y_pred, y_true):
        loss_elements = self.mse(y_pred, y_true)
        wrong_mask = (y_pred * y_true) < 0
        loss_elements[wrong_mask] *= self.alpha
        return torch.mean(loss_elements)


class SharpeRatioLoss(nn.Module):
    """Negative Sharpe Ratio (for maximization of risk-adjusted returns)."""
    def forward(self, y_pred, y_true):
        # Ensure shapes match
        if y_pred.dim() > 1:
            y_pred = y_pred[:, -1]
        if y_true.dim() > 1:
            y_true = y_true[:, -1]
        
        # Portfolio returns
        returns = y_pred * y_true
        mean_r = torch.mean(returns)
        std_r = torch.std(returns) + 1e-9
        sharpe = mean_r / std_r

        return -sharpe  # minimize negative Sharpe
