"""UT+SPINT decoder: the SPINT cross-attention decoder applied to frozen UT latents.

Tokens are time steps rather than neurons, so the IDEncoder, calibration input, dynamic
channel dropout and per-neuron read-in are removed, and a time position embedding is added.
"""
import torch
import torch.nn as nn

from src.models.spint import MultiLayerCrossAttention


class UTSpintModel(nn.Module):
    def __init__(self, model_dim, num_covariates, window_size, latent_dim=16,
                 num_heads=2, num_layers=1, tf_drop_rate=0.1):
        super(UTSpintModel, self).__init__()
        self.proj = nn.Linear(latent_dim, model_dim)
        self.pos = nn.Parameter(torch.randn(1, window_size, model_dim) * 0.02) # 1xWxH
        self.rep = nn.Parameter(torch.randn(1, num_covariates, model_dim)) # 1xCxH
        self.transformer = MultiLayerCrossAttention(num_layers=num_layers, d_model=model_dim, nhead=num_heads, dropout=tf_drop_rate)
        self.fc_out = nn.Linear(model_dim, window_size)

    def forward(self, z):
        kv = self.proj(z) + self.pos # BxWxd -> BxWxH
        q = self.rep.expand(z.size(0), -1, -1) # BxCxH
        out, _ = self.transformer(q, kv) # BxCxH
        return self.fc_out(out).permute(0, 2, 1) # BxCxH -> BxCxW -> BxWxC
